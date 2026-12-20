use crate::audio::{self, FeatureCache};
use crate::config::PreprocessorConfig;
use crate::decoder::TranscriptionResult;
use crate::decoder_tdt::ParakeetTDTDecoder;
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::hotwords::Hotwords;
use crate::model_tdt::{EncodedAudio, ParakeetTDTModel};
use crate::nemotron::SentencePieceVocab;
use crate::timestamps::{TimestampMode, process_timestamps, rebuild_text};
use crate::transcriber::Transcriber;
use crate::vocab::Vocabulary;
use std::path::{Path, PathBuf};

/// Primary and optional secondary results from [`ParakeetTDT::decode_encoded_pair`].
#[derive(Debug, Clone)]
pub struct DecodePair {
    pub primary: TranscriptionResult,
    /// `None` when `secondary` hotwords produced the exact same tokens as `primary`.
    pub secondary: Option<TranscriptionResult>,
}

/// Parakeet TDT model for multilingual ASR
pub struct ParakeetTDT {
    model: ParakeetTDTModel,
    decoder: ParakeetTDTDecoder,
    preprocessor_config: PreprocessorConfig,
    feature_cache: FeatureCache,
    model_dir: PathBuf,
}

impl ParakeetTDT {
    /// Load Parakeet TDT model from path with optional configuration.
    ///
    /// # Arguments
    /// * `path` - Directory containing encoder-model.onnx, decoder_joint-model.onnx, and vocab.txt
    /// * `config` - Optional execution configuration (defaults to CPU if None)
    ///
    /// With a burn GPU provider (e.g. [`ExecutionProvider::BurnWgpu`](crate::ExecutionProvider))
    /// the encoder runs on the GPU and the decoder/joint, which runs once per token, on burn's CPU
    /// backend: a GPU round trip per token costs more than the step itself. Use
    /// [`from_pretrained_with_joint_config`](Self::from_pretrained_with_joint_config) to choose.
    pub fn from_pretrained<P: AsRef<Path>>(
        path: P,
        config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let mut joint_config = config.clone();
        if let Some(c) = joint_config.as_mut() {
            c.execution_provider = c.execution_provider.per_token_provider();
        }
        Self::from_pretrained_with_joint_config(path, config, joint_config)
    }

    /// Load Parakeet TDT model from path, running the decoder/joint graph under its own execution
    /// configuration.
    ///
    /// The encoder and the decoder/joint are separate ONNX graphs and do not have to run on the
    /// same execution provider. Splitting them matters when a provider can take one graph and not
    /// the other, and the joint runs once per token, so where it runs is a decision of its own.
    ///
    /// # Arguments
    /// * `path` - Directory containing encoder-model.onnx, decoder_joint-model.onnx, and vocab.txt
    /// * `config` - Optional execution configuration for the encoder (defaults to CPU if None)
    /// * `joint_config` - Optional execution configuration for the decoder/joint (defaults to CPU
    ///   if None)
    pub fn from_pretrained_with_joint_config<P: AsRef<Path>>(
        path: P,
        config: Option<ExecutionConfig>,
        joint_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let path = path.as_ref();

        if !path.is_dir() {
            return Err(Error::Config(format!(
                "TDT model path must be a directory: {}",
                path.display()
            )));
        }

        let vocab_path = path.join("vocab.txt");
        if !vocab_path.exists() {
            return Err(Error::Config(format!(
                "vocab.txt not found in {}",
                path.display()
            )));
        }

        // TDT-specific preprocessor config (128 features instead of 80)
        let preprocessor_config = PreprocessorConfig {
            feature_extractor_type: "ParakeetFeatureExtractor".to_string(),
            feature_size: 128,
            hop_length: 160,
            n_fft: 512,
            padding_side: "right".to_string(),
            padding_value: 0.0,
            preemphasis: 0.97,
            processor_class: "ParakeetProcessor".to_string(),
            return_attention_mask: true,
            sampling_rate: 16000,
            win_length: 400,
        };

        let exec_config = config.unwrap_or_default();
        let joint_exec_config = joint_config.unwrap_or_else(|| {
            #[allow(unused_mut)]
            let mut joint = ExecutionConfig::default();
            #[cfg(feature = "ort")]
            {
                joint.environment = exec_config.environment.clone();
            }
            joint
        });

        // Load vocab first to get the actual vocabulary size
        let vocab = Vocabulary::from_file(&vocab_path)?;
        let vocab_size = vocab.size();

        let model = ParakeetTDTModel::from_pretrained_with_configs(
            path,
            exec_config,
            joint_exec_config,
            vocab_size,
        )?;
        let decoder = ParakeetTDTDecoder::from_vocab(vocab);
        let feature_cache = FeatureCache::from_config(&preprocessor_config);

        Ok(Self {
            model,
            decoder,
            preprocessor_config,
            feature_cache,
            model_dir: path.to_path_buf(),
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn preprocessor_config(&self) -> &PreprocessorConfig {
        &self.preprocessor_config
    }

    /// Returns `None` when `phrases` contains no encodable tokens.
    pub fn build_hotwords(&self, phrases: &[&str]) -> Option<Hotwords> {
        let vocab = self.decoder.vocab();
        let blank = vocab._blank_id.min(vocab.size());
        let vocab = SentencePieceVocab::from_bpe_pieces(vocab.id_to_token[..blank].to_vec());
        Hotwords::from_phrases(phrases, &vocab)
    }

    /// Words or phrases the model should prefer, like names. Casing doesn't matter. `alpha`
    /// sets how strong the boost is, and an empty list turns it off.
    ///
    /// A good start is `alpha` 1.5 for up to about 100 phrases and 1.0 for about 1000.
    /// Above 2, normal words start to get replaced by phrases.
    ///
    /// The boost only changes which token is written. It doesn't change when the model
    /// writes one.
    pub fn set_hotwords(&mut self, phrases: &[&str], alpha: f32) {
        let hotwords = self.build_hotwords(phrases);
        self.model.set_hotwords(hotwords.map(|h| (h, alpha)));
    }

    pub fn encode_samples(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<EncodedAudio> {
        let features = audio::extract_features_with_cache(
            audio,
            sample_rate,
            channels,
            &self.preprocessor_config,
            &self.feature_cache,
        )?;
        self.model.encode(features)
    }

    /// Uses only `hotwords` and ignores any configured via [`Self::set_hotwords`].
    pub fn decode_encoded(
        &mut self,
        encoded: &EncodedAudio,
        hotwords: Option<(&Hotwords, f32)>,
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        let (tokens, frame_indices, durations) = self.model.decode_encoded(encoded, hotwords)?;
        self.finish_decode(&tokens, &frame_indices, &durations, mode)
    }

    /// Decodes `encoded` with `primary` hotwords and forks a second decode with
    /// `secondary` layered on top of `primary` only if `secondary` changes a
    /// token. Overlapping tokens take the stronger bonus rather than stacking
    /// both weights. Ignores any hotwords configured via [`Self::set_hotwords`].
    pub fn decode_encoded_pair(
        &mut self,
        encoded: &EncodedAudio,
        primary: Option<(&Hotwords, f32)>,
        secondary: (&Hotwords, f32),
        mode: Option<TimestampMode>,
    ) -> Result<DecodePair> {
        let ((p_tokens, p_frames, p_durations), secondary_raw) = self
            .model
            .decode_encoded_pair(encoded, primary, secondary)?;
        let primary = self.finish_decode(&p_tokens, &p_frames, &p_durations, mode)?;
        let secondary = match secondary_raw {
            Some((s_tokens, s_frames, s_durations)) => {
                Some(self.finish_decode(&s_tokens, &s_frames, &s_durations, mode)?)
            }
            None => None,
        };
        Ok(DecodePair { primary, secondary })
    }

    fn finish_decode(
        &self,
        tokens: &[usize],
        frame_indices: &[usize],
        durations: &[usize],
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        let mut result = self.decoder.decode_with_timestamps(
            tokens,
            frame_indices,
            durations,
            self.preprocessor_config.hop_length,
            self.preprocessor_config.sampling_rate,
        )?;

        let mode = mode.unwrap_or(TimestampMode::Tokens);
        result.tokens = process_timestamps(&result.tokens, mode);
        result.text = rebuild_text(&result.tokens, mode);

        Ok(result)
    }

    /// Constrain decoding to a language's script, such as `"en"`, `"en-US"`, or `"ru"`.
    /// Pass `"auto"` (the default) to disable script filtering.
    ///
    /// Because Parakeet TDT has no encoder language input, `set_target_lang` suppresses
    /// vocabulary tokens outside the chosen script during greedy decoding. `"en"` allows
    /// ASCII plus `£` and `€`. Other Latin languages allow all Latin letters. Cyrillic and
    /// Greek languages allow their script plus ASCII letters and suppress `¡` and `¿`.
    pub fn set_target_lang(&mut self, lang: &str) -> Result<()> {
        let mask = suppression_mask(self.decoder.vocab(), lang)?;
        self.model.set_suppressed(mask);
        Ok(())
    }

    /// Language codes this model's vocabulary supports for [`Self::set_target_lang`].
    pub fn available_languages(&self) -> Vec<&'static str> {
        available_languages_for_vocab(self.decoder.vocab())
    }

    /// Multitalker TDT only: (speaker, everyone else) activity per 80 ms for the next
    /// transcription. `None` hears everyone; exports with a `speaker_gate` input then run
    /// exactly as the base model.
    pub fn set_speaker_targets(&mut self, targets: Option<(Vec<f32>, Vec<f32>)>) {
        self.model.set_speaker_targets(targets);
    }

    /// Multitalker TDT: whether `set_speaker_targets(None)` runs exactly the base model.
    pub fn has_speaker_gate(&self) -> bool {
        self.model.has_speaker_gate()
    }
}

impl Transcriber for ParakeetTDT {
    fn transcribe_samples(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        let encoded = self.encode_samples(audio, sample_rate, channels)?;
        let (tokens, frame_indices, durations) = self.model.decode_configured(&encoded)?;
        self.finish_decode(&tokens, &frame_indices, &durations, mode)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptPolicy {
    English,
    Latin,
    Cyrillic,
    Greek,
}

const MAX_LANG_TAG_BYTES: usize = 64;

const LANGUAGES: &[(&str, ScriptPolicy)] = &[
    ("bg", ScriptPolicy::Cyrillic),
    ("cs", ScriptPolicy::Latin),
    ("da", ScriptPolicy::Latin),
    ("de", ScriptPolicy::Latin),
    ("el", ScriptPolicy::Greek),
    ("en", ScriptPolicy::English),
    ("es", ScriptPolicy::Latin),
    ("et", ScriptPolicy::Latin),
    ("fi", ScriptPolicy::Latin),
    ("fr", ScriptPolicy::Latin),
    ("hr", ScriptPolicy::Latin),
    ("hu", ScriptPolicy::Latin),
    ("it", ScriptPolicy::Latin),
    ("lt", ScriptPolicy::Latin),
    ("lv", ScriptPolicy::Latin),
    ("mt", ScriptPolicy::Latin),
    ("nl", ScriptPolicy::Latin),
    ("pl", ScriptPolicy::Latin),
    ("pt", ScriptPolicy::Latin),
    ("ro", ScriptPolicy::Latin),
    ("ru", ScriptPolicy::Cyrillic),
    ("sk", ScriptPolicy::Latin),
    ("sl", ScriptPolicy::Latin),
    ("sv", ScriptPolicy::Latin),
    ("uk", ScriptPolicy::Cyrillic),
];

#[derive(Debug, Clone, Copy, Default)]
struct VocabScripts {
    has_non_ascii_latin: bool,
    has_cyrillic: bool,
    has_greek: bool,
}

impl VocabScripts {
    fn from_vocab(vocab: &Vocabulary) -> Self {
        let mut scripts = Self::default();
        for (id, piece) in vocab.id_to_token.iter().enumerate() {
            if id == vocab._blank_id || is_special_token(piece) {
                continue;
            }
            for c in piece.chars() {
                if !c.is_alphabetic() || c.is_ascii_alphabetic() {
                    continue;
                }
                if is_cyrillic(c) {
                    scripts.has_cyrillic = true;
                } else if is_greek(c) {
                    scripts.has_greek = true;
                } else if is_latin(c) {
                    scripts.has_non_ascii_latin = true;
                }
            }
        }
        scripts
    }

    fn supports(self, policy: ScriptPolicy) -> bool {
        match policy {
            ScriptPolicy::English => true,
            ScriptPolicy::Latin => self.has_non_ascii_latin,
            ScriptPolicy::Cyrillic => self.has_cyrillic,
            ScriptPolicy::Greek => self.has_greek,
        }
    }
}

fn available_languages_for_vocab(vocab: &Vocabulary) -> Vec<&'static str> {
    let scripts = VocabScripts::from_vocab(vocab);
    let mut langs: Vec<&'static str> = LANGUAGES
        .iter()
        .filter_map(|&(code, policy)| scripts.supports(policy).then_some(code))
        .collect();
    langs.push("auto");
    langs
}

fn parse_target_lang(lang: &str) -> Result<Option<ScriptPolicy>> {
    if lang.len() > MAX_LANG_TAG_BYTES {
        return Err(Error::Config("target language tag is too long".into()));
    }
    if lang.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let mut parts = lang.split(['-', '_']);
    let primary = parts.next().unwrap_or("");
    if parts.all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric()))
        && let Some((_, policy)) = LANGUAGES
            .iter()
            .find(|&&(code, _)| code.eq_ignore_ascii_case(primary))
    {
        return Ok(Some(*policy));
    }
    Err(Error::Config(format!(
        "unknown target language {lang:?}, try en, de, fr, ru, auto, ..."
    )))
}

fn suppression_mask(vocab: &Vocabulary, lang: &str) -> Result<Vec<bool>> {
    let Some(policy) = parse_target_lang(lang)? else {
        return Ok(Vec::new());
    };
    let scripts = VocabScripts::from_vocab(vocab);
    if !scripts.supports(policy) {
        return Err(Error::Config(format!(
            "target language '{lang}' is not supported by this model's vocabulary"
        )));
    }
    Ok(vocab
        .id_to_token
        .iter()
        .map(|piece| suppress_piece(piece, policy))
        .collect())
}

fn is_special_token(piece: &str) -> bool {
    piece.starts_with('<') && piece.ends_with('>')
}

fn is_latin(c: char) -> bool {
    c.is_alphabetic()
        && (c.is_ascii_alphabetic()
            || matches!(
                c,
                '\u{00AA}'
                    | '\u{00BA}'
                    | '\u{00C0}'..='\u{024F}'
                    | '\u{1E00}'..='\u{1EFF}'
                    | '\u{2C60}'..='\u{2C7F}'
                    | '\u{A720}'..='\u{A7FF}'
                    | '\u{AB30}'..='\u{AB6F}'
            ))
}

fn is_cyrillic(c: char) -> bool {
    matches!(
        c,
        '\u{0400}'..='\u{052F}'
            | '\u{1C80}'..='\u{1C8F}'
            | '\u{2DE0}'..='\u{2DFF}'
            | '\u{A640}'..='\u{A69F}'
    )
}

fn is_greek(c: char) -> bool {
    matches!(c, '\u{0370}'..='\u{03FF}' | '\u{1F00}'..='\u{1FFF}')
}

fn suppress_non_latin_script(c: char, in_script: fn(char) -> bool) -> bool {
    matches!(c, '¡' | '¿') || (c.is_alphabetic() && !c.is_ascii_alphabetic() && !in_script(c))
}

fn suppress_piece(piece: &str, policy: ScriptPolicy) -> bool {
    if is_special_token(piece) {
        return false;
    }
    piece.chars().any(|c| match policy {
        ScriptPolicy::English => !c.is_ascii() && !matches!(c, '\u{2581}' | '£' | '€'),
        ScriptPolicy::Latin => c.is_alphabetic() && !is_latin(c),
        ScriptPolicy::Cyrillic => suppress_non_latin_script(c, is_cyrillic),
        ScriptPolicy::Greek => suppress_non_latin_script(c, is_greek),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_vocab(pieces: &[&str]) -> Vocabulary {
        let mut id_to_token: Vec<String> = pieces.iter().map(|s| (*s).to_string()).collect();
        let blank_id = id_to_token.len();
        id_to_token.push("<blk>".to_string());
        Vocabulary {
            id_to_token,
            _blank_id: blank_id,
        }
    }

    fn multilingual_vocab() -> Vocabulary {
        make_vocab(&[
            "<unk>",
            "<|en|>",
            "▁hello",
            "▁API",
            "123",
            "$",
            "£",
            "€",
            "▁café",
            "▁über",
            "▁1ª",
            "▁2º",
            "▁¡hola",
            "▁¿que",
            "▁«quote»",
            "¥",
            "e\u{0301}",
            "▁привет",
            "▁Її",
            "▁γεια",
        ])
    }

    fn suppressed_pieces<'a>(vocab: &'a Vocabulary, lang: &str) -> Vec<&'a str> {
        let mask = suppression_mask(vocab, lang).unwrap();
        vocab
            .id_to_token
            .iter()
            .enumerate()
            .filter_map(|(id, piece)| {
                mask.get(id)
                    .copied()
                    .unwrap_or(false)
                    .then_some(piece.as_str())
            })
            .collect()
    }

    // Apps share models across threads, on every backend.
    #[test]
    fn parakeet_tdt_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ParakeetTDT>();
    }

    #[test]
    fn target_lang_accepts_case_and_region_subtags() {
        let vocab = multilingual_vocab();
        assert!(suppression_mask(&vocab, "auto").unwrap().is_empty());
        assert!(suppression_mask(&vocab, "AUTO").unwrap().is_empty());
        assert_eq!(
            suppression_mask(&vocab, "en").unwrap(),
            suppression_mask(&vocab, "EN-us").unwrap()
        );
        assert_eq!(
            suppression_mask(&vocab, "ru").unwrap(),
            suppression_mask(&vocab, "ru_RU").unwrap()
        );
        assert_eq!(
            suppression_mask(&vocab, "pt").unwrap(),
            suppression_mask(&vocab, "pt-BR").unwrap()
        );
    }

    #[test]
    fn target_lang_rejects_unknown_and_malformed_codes() {
        let vocab = multilingual_vocab();
        let overlong = format!("en-{}", "a".repeat(MAX_LANG_TAG_BYTES));
        for bad in [
            "",
            " ",
            " en ",
            "en-",
            "en--US",
            "en-US!",
            "en-US ",
            "auto-US",
            "ja",
            "zh",
            "xx",
            "english",
            overlong.as_str(),
        ] {
            assert!(suppression_mask(&vocab, bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn english_allows_ascii_and_currency_only() {
        let vocab = multilingual_vocab();
        assert_eq!(
            suppressed_pieces(&vocab, "en"),
            vec![
                "▁café",
                "▁über",
                "▁1ª",
                "▁2º",
                "▁¡hola",
                "▁¿que",
                "▁«quote»",
                "¥",
                "e\u{0301}",
                "▁привет",
                "▁Її",
                "▁γεια",
            ]
        );
    }

    #[test]
    fn non_english_latin_blocks_cyrillic_and_greek() {
        let vocab = multilingual_vocab();
        assert_eq!(
            suppressed_pieces(&vocab, "de"),
            vec!["▁привет", "▁Її", "▁γεια"]
        );
        assert_eq!(
            suppressed_pieces(&vocab, "es"),
            vec!["▁привет", "▁Її", "▁γεια"]
        );
    }

    #[test]
    fn cyrillic_and_greek_keep_ascii_latin_and_currency() {
        let vocab = multilingual_vocab();
        assert_eq!(
            suppressed_pieces(&vocab, "ru"),
            vec!["▁café", "▁über", "▁1ª", "▁2º", "▁¡hola", "▁¿que", "▁γεια",]
        );
        assert_eq!(
            suppressed_pieces(&vocab, "uk"),
            vec!["▁café", "▁über", "▁1ª", "▁2º", "▁¡hola", "▁¿que", "▁γεια",]
        );
        assert_eq!(
            suppressed_pieces(&vocab, "el"),
            vec![
                "▁café",
                "▁über",
                "▁1ª",
                "▁2º",
                "▁¡hola",
                "▁¿que",
                "▁привет",
                "▁Її",
            ]
        );
    }

    #[test]
    fn partial_script_vocabs_only_advertise_present_scripts() {
        let cyrillic_only = make_vocab(&["<unk>", "▁hello", "▁привет"]);
        assert_eq!(
            available_languages_for_vocab(&cyrillic_only),
            vec!["bg", "en", "ru", "uk", "auto"]
        );
        assert!(suppression_mask(&cyrillic_only, "ru").is_ok());
        assert!(suppression_mask(&cyrillic_only, "de").is_err());
        assert!(suppression_mask(&cyrillic_only, "el").is_err());

        let latin_only = make_vocab(&["<unk>", "▁hello", "▁über"]);
        assert!(available_languages_for_vocab(&latin_only).contains(&"de"));
        assert!(!available_languages_for_vocab(&latin_only).contains(&"ru"));
        assert!(!available_languages_for_vocab(&latin_only).contains(&"el"));
        assert!(suppression_mask(&latin_only, "de").is_ok());
        assert!(suppression_mask(&latin_only, "ru").is_err());
        assert!(suppression_mask(&latin_only, "el").is_err());
    }

    #[test]
    fn english_only_vocab_rejects_non_english_languages() {
        let vocab = make_vocab(&["<unk>", "▁hello", "▁world", "$", "123"]);
        assert_eq!(available_languages_for_vocab(&vocab), vec!["en", "auto"]);
        assert!(suppression_mask(&vocab, "en").unwrap().iter().all(|&s| !s));
        assert!(suppression_mask(&vocab, "en-GB").is_ok());
        assert!(suppression_mask(&vocab, "auto").unwrap().is_empty());
        assert!(suppression_mask(&vocab, "ru").is_err());
        assert!(suppression_mask(&vocab, "de").is_err());
        assert!(suppression_mask(&vocab, "el").is_err());
    }

    #[test]
    fn every_available_language_is_accepted_and_never_suppresses_blank() {
        let vocab = multilingual_vocab();
        let langs = available_languages_for_vocab(&vocab);
        assert_eq!(langs.len(), 26);
        for lang in langs {
            let mask = suppression_mask(&vocab, lang).unwrap();
            assert!(
                !mask.get(vocab._blank_id).copied().unwrap_or(false),
                "blank suppressed for {lang}"
            );
        }
    }
}
