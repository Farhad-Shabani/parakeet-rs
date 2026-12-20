#[cfg(feature = "burn")]
use crate::burn_backend::tdt::{TdtDecoderJoint, TdtEncoder};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::hotwords::Hotwords;
#[cfg(feature = "ort")]
use ndarray::Array1;
use ndarray::{Array2, Array3};
#[cfg(feature = "ort")]
use ort::session::Session;
use std::path::{Path, PathBuf};

/// TDT model configs
#[derive(Debug, Clone)]
pub struct TDTModelConfig {
    pub vocab_size: usize,
}

impl TDTModelConfig {
    /// Create config with specified vocab size
    pub fn new(vocab_size: usize) -> Self {
        Self { vocab_size }
    }
}

pub struct ParakeetTDTModel {
    encoder: Encoder,
    decoder_joint: DecoderJoint,
    config: TDTModelConfig,
    speaker_targets: Option<(Vec<f32>, Vec<f32>)>,
    /// The hotwords and their alpha, see [`ParakeetTDT::set_hotwords`](crate::ParakeetTDT).
    hotwords: Option<(Hotwords, f32)>,
    suppressed: Vec<bool>,
}

pub type TdtDecodeOutput = (Vec<usize>, Vec<usize>, Vec<usize>);

pub struct EncodedAudio {
    outputs: Array3<f32>,
}

impl std::fmt::Debug for EncodedAudio {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EncodedAudio")
            .field("frames", &self.outputs.shape()[2])
            .finish()
    }
}

/// The encoder graph, on whichever backend its execution configuration selects.
enum Encoder {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<TdtEncoder>),
}

/// The decoder/joint graph, on whichever backend its execution configuration selects.
enum DecoderJoint {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<TdtDecoderJoint>),
}

impl Encoder {
    fn load(path: &Path, config: &ExecutionConfig) -> Result<Self> {
        #[cfg(feature = "burn")]
        if config.execution_provider.is_burn() {
            return Ok(Self::Burn(Box::new(TdtEncoder::load(
                path,
                config.execution_provider,
            )?)));
        }
        #[cfg(feature = "ort")]
        {
            Ok(Self::Ort(config.build_session(path)?))
        }
        #[cfg(not(feature = "ort"))]
        {
            Err(Error::Config(format!(
                "{:?} needs the `ort` feature",
                config.execution_provider
            )))
        }
    }

    /// Whether the export has the `speaker_gate` input
    fn has_speaker_gate(&self) -> bool {
        match self {
            #[cfg(feature = "ort")]
            Self::Ort(session) => session.inputs().iter().any(|i| i.name() == "speaker_gate"),
            #[cfg(feature = "burn")]
            Self::Burn(encoder) => encoder.has_speaker_gate(),
        }
    }
}

impl DecoderJoint {
    #[cfg_attr(not(feature = "burn"), allow(unused_variables))]
    fn load(path: &Path, config: &ExecutionConfig, vocab_size: usize) -> Result<Self> {
        #[cfg(feature = "burn")]
        if config.execution_provider.is_burn() {
            return Ok(Self::Burn(Box::new(TdtDecoderJoint::load(
                path,
                config.execution_provider,
                vocab_size,
            )?)));
        }
        #[cfg(feature = "ort")]
        {
            Ok(Self::Ort(config.build_session(path)?))
        }
        #[cfg(not(feature = "ort"))]
        {
            Err(Error::Config(format!(
                "{:?} needs the `ort` feature",
                config.execution_provider
            )))
        }
    }
}

impl ParakeetTDTModel {
    /// Load a TDT model, running the encoder and the decoder/joint under separate execution
    /// configurations.
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing encoder and decoder_joint ONNX files
    /// * `exec_config` - Execution configuration for the encoder session
    /// * `joint_config` - Execution configuration for the decoder/joint session
    /// * `vocab_size` - Vocabulary size (number of tokens including blank)
    pub fn from_pretrained_with_configs<P: AsRef<Path>>(
        model_dir: P,
        exec_config: ExecutionConfig,
        joint_config: ExecutionConfig,
        vocab_size: usize,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();

        if vocab_size == 0 {
            return Err(Error::Config("TDT vocabulary is empty".into()));
        }
        let encoder_int8 = !exec_config.execution_provider.is_burn();
        let joint_int8 = !joint_config.execution_provider.is_burn();
        let encoder_path = Self::find_encoder(model_dir, encoder_int8)?;
        let decoder_joint_path = Self::find_decoder_joint(model_dir, joint_int8)?;

        let config = TDTModelConfig::new(vocab_size);

        let encoder = Encoder::load(&encoder_path, &exec_config)?;
        let decoder_joint = DecoderJoint::load(&decoder_joint_path, &joint_config, vocab_size)?;

        Ok(Self {
            encoder,
            decoder_joint,
            config,
            speaker_targets: None,
            hotwords: None,
            suppressed: Vec::new(),
        })
    }

    /// Multitalker TDT only: (speaker, everyone else) activity, one value per 80 ms.
    pub fn set_speaker_targets(&mut self, targets: Option<(Vec<f32>, Vec<f32>)>) {
        self.speaker_targets = targets;
    }

    pub fn set_hotwords(&mut self, hotwords: Option<(Hotwords, f32)>) {
        self.hotwords = hotwords;
    }

    pub(crate) fn set_suppressed(&mut self, mut suppressed: Vec<bool>) {
        if let Some(blank) = self.config.vocab_size.checked_sub(1)
            && let Some(slot) = suppressed.get_mut(blank)
        {
            *slot = false;
        }
        self.suppressed = if suppressed.contains(&true) {
            suppressed
        } else {
            Vec::new()
        };
    }

    /// Multitalker TDT: whether no targets runs the plain base model.
    pub fn has_speaker_gate(&self) -> bool {
        self.encoder.has_speaker_gate()
    }
    //file names simply from: https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/tree/main
    /// `int8`: whether int8 exports may be picked (burn runs fp32 exports only).
    fn find_encoder(dir: &Path, int8: bool) -> Result<PathBuf> {
        let candidates = [
            "encoder-model.onnx",
            "encoder.onnx",
            "encoder-model.int8.onnx",
        ];
        for candidate in &candidates {
            let path = dir.join(candidate);
            if path.exists() && (int8 || !candidate.contains(".int8.")) {
                return Ok(path);
            }
        }
        // fallback
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && name.starts_with("encoder")
                    && name.ends_with(".onnx")
                    && (int8 || !name.contains(".int8."))
                {
                    return Ok(path);
                }
            }
        }
        Err(Error::Config(format!(
            "No encoder model found in {}",
            dir.display()
        )))
    }

    fn find_decoder_joint(dir: &Path, int8: bool) -> Result<PathBuf> {
        let candidates = [
            "decoder_joint-model.onnx",
            "decoder_joint-model.int8.onnx",
            "decoder_joint.onnx",
            "decoder-model.onnx",
        ];
        for candidate in &candidates {
            let path = dir.join(candidate);
            if path.exists() && (int8 || !candidate.contains(".int8.")) {
                return Ok(path);
            }
        }
        Err(Error::Config(format!(
            "No decoder_joint model found in {}",
            dir.display()
        )))
    }

    pub fn encode(&mut self, features: Array2<f32>) -> Result<EncodedAudio> {
        let (outputs, _encoded_len) = self.run_encoder(&features)?;
        Ok(EncodedAudio { outputs })
    }

    /// Uses only `hotwords` and ignores any configured via [`Self::set_hotwords`].
    pub fn decode_encoded(
        &mut self,
        encoded: &EncodedAudio,
        hotwords: Option<(&Hotwords, f32)>,
    ) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        self.decoder_joint
            .greedy_decode(&self.config, &self.suppressed, encoded, hotwords)
    }

    /// Decodes `encoded` with `primary` hotwords and forks a `secondary` decode
    /// only if `secondary` changes a token. Returns `None` for the second pass
    /// when both decodes are identical.
    pub fn decode_encoded_pair(
        &mut self,
        encoded: &EncodedAudio,
        primary: Option<(&Hotwords, f32)>,
        secondary: (&Hotwords, f32),
    ) -> Result<(TdtDecodeOutput, Option<TdtDecodeOutput>)> {
        self.decoder_joint.greedy_decode_pair(
            &self.config,
            &self.suppressed,
            encoded,
            primary,
            secondary,
        )
    }

    pub(crate) fn decode_configured(
        &mut self,
        encoded: &EncodedAudio,
    ) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let hotwords = self.hotwords.as_ref().map(|(h, alpha)| (h, *alpha));
        self.decoder_joint
            .greedy_decode(&self.config, &self.suppressed, encoded, hotwords)
    }

    fn run_encoder(&mut self, features: &Array2<f32>) -> Result<(Array3<f32>, i64)> {
        let batch_size = 1;
        let time_steps = features.shape()[0];
        let feature_size = features.shape()[1];

        // TDT encoder expects (batch, features, time) not (batch, time, features)
        let input = features
            .t()
            .to_shape((batch_size, feature_size, time_steps))
            .map_err(|e| Error::Model(format!("Failed to reshape encoder input: {e}")))?
            .to_owned();

        match &mut self.encoder {
            #[cfg(feature = "ort")]
            Encoder::Ort(session) => {
                let input_length = Array1::from_vec(vec![time_steps as i64]);

                let mut inputs: Vec<(String, ort::session::SessionInputValue)> = vec![
                    (
                        "audio_signal".into(),
                        ort::value::Value::from_array(input)?.into(),
                    ),
                    (
                        "length".into(),
                        ort::value::Value::from_array(input_length)?.into(),
                    ),
                ];
                let multitalker = session.inputs().iter().any(|i| i.name() == "spk_targets");
                match (&self.speaker_targets, multitalker) {
                    (Some(_), false) => {
                        return Err(Error::Config(
                            "speaker targets need a multitalker TDT encoder (spk_targets input)"
                                .into(),
                        ));
                    }
                    (targets, true) => {
                        // No targets: one frame, stretched by the encoder to the whole input.
                        let (spk, bg) = targets.clone().unwrap_or((vec![1.0], vec![0.0]));
                        for (name, mask) in [("spk_targets", spk), ("bg_spk_targets", bg)] {
                            let len = mask.len();
                            let mask = Array2::from_shape_vec((1, len), mask)
                                .map_err(|e| Error::Model(format!("{name}: {e}")))?;
                            inputs.push((name.into(), ort::value::Value::from_array(mask)?.into()));
                        }
                        //  so no targets gives exactly the base model.
                        if session.inputs().iter().any(|i| i.name() == "speaker_gate") {
                            let on = if targets.is_some() { 1.0f32 } else { 0.0 };
                            let gate = Array1::from_vec(vec![on]);
                            inputs.push((
                                "speaker_gate".into(),
                                ort::value::Value::from_array(gate)?.into(),
                            ));
                        }
                    }
                    (None, false) => {}
                }
                let outputs = session.run(inputs)?;

                // TDT encoder outputs [batch, encoder_dim, time] directly
                let encoder_array =
                    crate::tensor_utils::extract_3d_f32(&outputs["outputs"], "encoder output")?;
                let encoded_len = crate::tensor_utils::extract_scalar_i64(
                    &outputs["encoded_lengths"],
                    "encoder lengths",
                )?;

                Ok((encoder_array, encoded_len))
            }
            #[cfg(feature = "burn")]
            Encoder::Burn(encoder) => encoder.run(input, self.speaker_targets.as_ref()),
        }
    }
}

struct DecodeParams<'a> {
    vocab_size: usize,
    suppressed: &'a [bool],
    hotwords: Option<(&'a Hotwords, f32)>,
}

struct DecodeState {
    state_h: Array3<f32>,
    state_c: Array3<f32>,
    hotword_state: usize,
}

struct DecodeCursor {
    t: usize,
    emitted_tokens: usize,
    last_emitted_token: i32,
    state: DecodeState,
    tokens: Vec<usize>,
    frame_indices: Vec<usize>,
    durations: Vec<usize>,
}

impl DecodeCursor {
    fn new(blank_id: usize) -> Self {
        Self {
            t: 0,
            emitted_tokens: 0,
            last_emitted_token: blank_id as i32,
            // States: (num_layers=2, batch=1, hidden_dim=640)
            state: DecodeState {
                state_h: Array3::<f32>::zeros((2, 1, 640)),
                state_c: Array3::<f32>::zeros((2, 1, 640)),
                hotword_state: 0,
            },
            tokens: Vec::new(),
            frame_indices: Vec::new(),
            durations: Vec::new(),
        }
    }

    fn into_output(self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        (self.tokens, self.frame_indices, self.durations)
    }
}

struct ShadowTrack<'a> {
    hotwords: (&'a Hotwords, f32),
    hotword_state: usize,
    fork: Option<DecodeCursor>,
}

const MAX_TOKENS_PER_STEP: usize = 10;

fn advance_cursor(
    t: usize,
    emitted_tokens: usize,
    token_id: usize,
    blank_id: usize,
    duration_step: usize,
) -> (usize, usize) {
    let emitted = if token_id != blank_id {
        emitted_tokens + 1
    } else {
        emitted_tokens
    };
    if duration_step > 0 {
        (t + duration_step, 0)
    } else if token_id == blank_id || emitted >= MAX_TOKENS_PER_STEP {
        (t + 1, 0)
    } else {
        (t, emitted)
    }
}

impl DecoderJoint {
    /// Run the decoder/joint for one encoder frame `[1, encoder_dim, 1]`: returns the token,
    /// the predicted duration, and an optional diverged shadow token when `shadow` is active and
    /// has not yet forked. Updates LSTM state when emitting a non-blank token.
    fn joint_step(
        &mut self,
        params: &DecodeParams<'_>,
        frame: Array3<f32>,
        last_token: i32,
        state: &mut DecodeState,
        shadow: Option<&mut ShadowTrack<'_>>,
    ) -> Result<(usize, usize, Option<usize>)> {
        let blank_id = params.vocab_size - 1;
        match self {
            #[cfg(feature = "ort")]
            DecoderJoint::Ort(session) => {
                // Current token for prediction network
                let targets = Array2::from_shape_vec((1, 1), vec![last_token])
                    .map_err(|e| Error::Model(format!("Failed to create targets: {e}")))?;

                let outputs = session.run(ort::inputs!(
                    "encoder_outputs" => ort::value::Value::from_array(frame)?,
                    "targets" => ort::value::Value::from_array(targets)?,
                    "target_length" => ort::value::Value::from_array(Array1::from_vec(vec![1i32]))?,
                    "input_states_1" => ort::value::Value::from_array(state.state_h.clone())?,
                    "input_states_2" => ort::value::Value::from_array(state.state_c.clone())?
                ))?;

                // Extract logits
                let (_, logits_data) = outputs["outputs"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| Error::Model(format!("Failed to extract logits: {e}")))?;
                let (token_id, duration_step, alt_token) =
                    choose_with_shadow(logits_data, params, &mut state.hotword_state, shadow);

                if token_id != blank_id {
                    // Update states when we emit a token
                    if let Ok((h_shape, h_data)) =
                        outputs["output_states_1"].try_extract_tensor::<f32>()
                    {
                        let dims = h_shape.as_ref();
                        state.state_h = Array3::from_shape_vec(
                            (dims[0] as usize, dims[1] as usize, dims[2] as usize),
                            h_data.to_vec(),
                        )
                        .map_err(|e| Error::Model(format!("Failed to update state_h: {e}")))?;
                    }
                    if let Ok((c_shape, c_data)) =
                        outputs["output_states_2"].try_extract_tensor::<f32>()
                    {
                        let dims = c_shape.as_ref();
                        state.state_c = Array3::from_shape_vec(
                            (dims[0] as usize, dims[1] as usize, dims[2] as usize),
                            c_data.to_vec(),
                        )
                        .map_err(|e| Error::Model(format!("Failed to update state_c: {e}")))?;
                    }
                }
                Ok((token_id, duration_step, alt_token))
            }
            #[cfg(feature = "burn")]
            DecoderJoint::Burn(decoder) => {
                let step =
                    decoder.step(frame.view(), last_token, &state.state_h, &state.state_c)?;
                let (token_id, duration_step, alt_token) =
                    choose_with_shadow(&step.logits, params, &mut state.hotword_state, shadow);
                if token_id != blank_id {
                    state.state_h = step.state_h;
                    state.state_c = step.state_c;
                }
                Ok((token_id, duration_step, alt_token))
            }
        }
    }

    fn greedy_decode(
        &mut self,
        config: &TDTModelConfig,
        suppressed: &[bool],
        encoded: &EncodedAudio,
        hotwords: Option<(&Hotwords, f32)>,
    ) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let blank_id = config.vocab_size - 1;
        let cursor = DecodeCursor::new(blank_id);
        self.greedy_decode_from(config, suppressed, encoded, hotwords, cursor, None)
    }

    fn greedy_decode_pair(
        &mut self,
        config: &TDTModelConfig,
        suppressed: &[bool],
        encoded: &EncodedAudio,
        primary: Option<(&Hotwords, f32)>,
        secondary: (&Hotwords, f32),
    ) -> Result<(TdtDecodeOutput, Option<TdtDecodeOutput>)> {
        let blank_id = config.vocab_size - 1;
        let cursor = DecodeCursor::new(blank_id);
        let mut shadow = ShadowTrack {
            hotwords: secondary,
            hotword_state: 0,
            fork: None,
        };
        let plain = self.greedy_decode_from(
            config,
            suppressed,
            encoded,
            primary,
            cursor,
            Some(&mut shadow),
        )?;
        let boosted = match shadow.fork {
            Some(fork_cursor) => Some(self.greedy_decode_from(
                config,
                suppressed,
                encoded,
                Some(secondary),
                fork_cursor,
                None,
            )?),
            None => None,
        };
        Ok((plain, boosted))
    }

    fn greedy_decode_from(
        &mut self,
        config: &TDTModelConfig,
        suppressed: &[bool],
        encoded: &EncodedAudio,
        hotwords: Option<(&Hotwords, f32)>,
        mut cursor: DecodeCursor,
        mut shadow: Option<&mut ShadowTrack<'_>>,
    ) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let encoder_out = &encoded.outputs;
        // encoder_out shape: [batch, encoder_dim, time]
        let encoder_dim = encoder_out.shape()[1];
        let time_steps = encoder_out.shape()[2];
        let vocab_size = config.vocab_size;
        let blank_id = vocab_size - 1;
        let params = DecodeParams {
            vocab_size,
            suppressed,
            hotwords,
        };

        // Frame-by-frame RNN-T/TDT greedy decoding
        while cursor.t < time_steps {
            // Get single encoder frame: slice [0, :, t] and reshape to [1, encoder_dim, 1]
            let frame = encoder_out.slice(ndarray::s![0, .., cursor.t]).to_owned();
            let frame_reshaped = frame
                .to_shape((1, encoder_dim, 1))
                .map_err(|e| Error::Model(format!("Failed to reshape frame: {e}")))?
                .to_owned();

            let (token_id, duration_step, alt_token) = self.joint_step(
                &params,
                frame_reshaped,
                cursor.last_emitted_token,
                &mut cursor.state,
                shadow.as_deref_mut(),
            )?;

            let (next_t, next_emitted) = advance_cursor(
                cursor.t,
                cursor.emitted_tokens,
                token_id,
                blank_id,
                duration_step,
            );

            if token_id != blank_id {
                if let Some(alt_token) = alt_token
                    && let Some(shadow) = shadow.as_deref_mut()
                {
                    let mut alt_tokens = cursor.tokens.clone();
                    let mut alt_frames = cursor.frame_indices.clone();
                    let mut alt_durations = cursor.durations.clone();
                    alt_tokens.push(alt_token);
                    alt_frames.push(cursor.t);
                    alt_durations.push(duration_step);
                    shadow.fork = Some(DecodeCursor {
                        t: next_t,
                        emitted_tokens: next_emitted,
                        last_emitted_token: alt_token as i32,
                        state: DecodeState {
                            state_h: cursor.state.state_h.clone(),
                            state_c: cursor.state.state_c.clone(),
                            hotword_state: shadow.hotword_state,
                        },
                        tokens: alt_tokens,
                        frame_indices: alt_frames,
                        durations: alt_durations,
                    });
                }
                cursor.tokens.push(token_id);
                cursor.frame_indices.push(cursor.t);
                cursor.durations.push(duration_step);
                cursor.last_emitted_token = token_id as i32;
            }
            cursor.t = next_t;
            cursor.emitted_tokens = next_emitted;
        }

        Ok(cursor.into_output())
    }
}

fn is_suppressed(suppressed: &[bool], id: usize) -> bool {
    suppressed.get(id).copied().unwrap_or(false)
}

fn argmax_allowed(values: &[f32], suppressed: &[bool]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    let update = |best: &mut Option<(usize, f32)>, idx: usize, val: f32| {
        if best.is_none_or(|(_, best_val)| !val.is_nan() && (best_val.is_nan() || val > best_val)) {
            *best = Some((idx, val));
        }
    };
    if suppressed.is_empty() {
        for (idx, &val) in values.iter().enumerate() {
            update(&mut best, idx, val);
        }
    } else {
        for (idx, &val) in values.iter().enumerate() {
            if !is_suppressed(suppressed, idx) {
                update(&mut best, idx, val);
            }
        }
    }
    best.map(|(idx, _)| idx)
}

/// The token and the duration a TDT joint output predicts: it holds `vocab_size` token logits
/// followed by the duration logits.
fn pick(logits: &[f32], vocab_size: usize, suppressed: &[bool]) -> (usize, usize) {
    let (vocab_logits, duration_logits) = logits.split_at(vocab_size.min(logits.len()));
    let token_id = argmax_allowed(vocab_logits, suppressed).unwrap_or(vocab_size - 1);
    let duration_step = argmax_allowed(duration_logits, &[]).unwrap_or(0);
    (token_id, duration_step)
}

/// With hotwords set and `token` not blank, picks the token again with the bonus added.
/// Blank stays blank, as in NeMo.
fn boost(
    hotwords: Option<(&Hotwords, f32)>,
    logits: &[f32],
    token: usize,
    blank: usize,
    suppressed: &[bool],
    state: &mut usize,
) -> usize {
    match hotwords {
        Some((hotwords, alpha)) if token != blank => {
            let non_blank = &logits[..blank.min(logits.len())];
            let mut boosted = non_blank.to_vec();
            hotwords.add_bonus(*state, alpha, &mut boosted);
            match argmax_allowed(&boosted, suppressed) {
                Some(picked) => {
                    *state = hotwords.step(*state, picked).1;
                    picked
                }
                None => token,
            }
        }
        _ => token,
    }
}

#[cfg(test)]
fn choose(
    logits: &[f32],
    vocab_size: usize,
    suppressed: &[bool],
    hotwords: Option<(&Hotwords, f32)>,
    state: &mut usize,
) -> (usize, usize) {
    let blank_id = vocab_size - 1;
    let (token_id, duration_step) = pick(logits, vocab_size, suppressed);
    let token_id = boost(hotwords, logits, token_id, blank_id, suppressed, state);
    (token_id, duration_step)
}

fn choose_with_shadow(
    logits: &[f32],
    params: &DecodeParams<'_>,
    primary_state: &mut usize,
    shadow: Option<&mut ShadowTrack<'_>>,
) -> (usize, usize, Option<usize>) {
    let blank_id = params.vocab_size - 1;
    let (raw_token, duration_step) = pick(logits, params.vocab_size, params.suppressed);
    let token_id = boost(
        params.hotwords,
        logits,
        raw_token,
        blank_id,
        params.suppressed,
        primary_state,
    );
    let alt_token = match shadow {
        Some(shadow) if shadow.fork.is_none() => {
            let shadow_token = boost(
                Some(shadow.hotwords),
                logits,
                raw_token,
                blank_id,
                params.suppressed,
                &mut shadow.hotword_state,
            );
            (shadow_token != token_id).then_some(shadow_token)
        }
        _ => None,
    };
    (token_id, duration_step, alt_token)
}

#[cfg(test)]
mod tests {
    use super::{choose, pick};
    use crate::hotwords::Hotwords;

    #[test]
    fn pick_splits_token_and_duration_logits() {
        // vocabulary of 3, then 2 duration logits
        assert_eq!(pick(&[0.1, 0.9, 0.2, 0.3, 0.7], 3, &[]), (1, 1));
        // no duration logits: duration 0
        assert_eq!(pick(&[0.1, 0.2, 0.9], 3, &[]), (2, 0));
    }

    #[test]
    fn pick_and_boost_skip_nan_and_prefer_first_on_tie() {
        let logits = [1.0, f32::NAN, 2.0, 2.0, 0.5, 0.3, 0.7];
        let suppressed = [true, false, false, false, false];
        let mut state = 0;
        assert_eq!(choose(&logits, 5, &suppressed, None, &mut state), (2, 1));

        let hw = Hotwords::new(&[vec![3]]).unwrap();
        let mut state = 0;
        assert_eq!(
            choose(&logits, 5, &suppressed, Some((&hw, 0.0)), &mut state),
            (2, 1)
        );
    }

    #[test]
    fn suppressed_token_is_never_picked_or_boosted() {
        let logits = [0.0, 2.0, 1.0, 0.5, 0.3, 0.7];
        let suppressed = [false, true, false, false];
        let mut state = 0;
        assert_eq!(choose(&logits, 4, &suppressed, None, &mut state), (2, 1));

        let hw = Hotwords::new(&[vec![1]]).unwrap();
        let mut state = 0;
        assert_eq!(
            choose(&logits, 4, &suppressed, Some((&hw, 10.0)), &mut state),
            (2, 1)
        );
    }

    #[test]
    fn suppressing_highest_token_allows_blank_to_win() {
        let logits = [-1.0, 3.0, 0.2, 1.5, 0.1, 0.9];
        let suppressed = [false, true, false, false];
        let hw = Hotwords::new(&[vec![2]]).unwrap();
        let mut state = 0;
        assert_eq!(
            choose(&logits, 4, &suppressed, Some((&hw, 10.0)), &mut state),
            (3, 1)
        );
    }

    #[test]
    fn hotword_still_boosts_allowed_tokens_with_mask_active() {
        let logits = [1.5, 5.0, 1.0, 0.0, 0.2, 0.8];
        let suppressed = [false, true, false, false];
        let hw = Hotwords::new(&[vec![2]]).unwrap();
        let mut state = 0;
        assert_eq!(
            choose(&logits, 4, &suppressed, Some((&hw, 1.0)), &mut state),
            (2, 1)
        );
    }

    #[test]
    fn hotword_state_advances_across_steps_with_mask_active() {
        let suppressed = [false, true, false, false, false];
        let hw = Hotwords::new(&[vec![2, 3]]).unwrap();
        let mut state = 0;

        let step1 = [1.5, 9.0, 1.0, 0.0, 0.0, 0.2, 0.8];
        assert_eq!(
            choose(&step1, 5, &suppressed, Some((&hw, 1.0)), &mut state),
            (2, 1)
        );
        assert_ne!(state, 0);

        let step2 = [2.5, 9.0, 0.0, 1.0, 0.0, 0.9, 0.1];
        assert_eq!(
            choose(&step2, 5, &suppressed, Some((&hw, 1.0)), &mut state),
            (3, 0)
        );
    }

    #[test]
    fn encoded_audio_debug_reports_shape_without_values() {
        let encoded = super::EncodedAudio {
            outputs: ndarray::Array3::<f32>::zeros((1, 4, 7)),
        };
        let rendered = format!("{encoded:?}");
        assert!(rendered.contains("frames: 7"), "{rendered}");
    }

    #[test]
    fn shadow_tracking_reports_none_until_a_token_flips() {
        let hw = Hotwords::new(&[vec![1, 2]]).unwrap();
        let params = super::DecodeParams {
            vocab_size: 4,
            suppressed: &[],
            hotwords: None,
        };
        let mut primary_state = 0;
        let mut shadow = super::ShadowTrack {
            hotwords: (&hw, 1.0),
            hotword_state: 0,
            fork: None,
        };

        // Token 1 wins without boosting too -> no flip, but shadow trie advances.
        let step1 = [0.2, 5.0, 0.1, 0.0, 0.1, 0.9];
        assert_eq!(
            super::choose_with_shadow(&step1, &params, &mut primary_state, Some(&mut shadow)),
            (1, 1, None)
        );
        assert_ne!(shadow.hotword_state, 0);

        // Blank stays blank -> no flip.
        let step2 = [0.1, 0.1, 0.1, 5.0, 0.1, 0.9];
        assert_eq!(
            super::choose_with_shadow(&step2, &params, &mut primary_state, Some(&mut shadow)),
            (3, 1, None)
        );

        // Token 0 leads plainly, but depth-2 bonus flips winner to token 2.
        let step3 = [2.5, 0.1, 1.0, 0.0, 0.9, 0.1];
        assert_eq!(
            super::choose_with_shadow(&step3, &params, &mut primary_state, Some(&mut shadow)),
            (0, 0, Some(2))
        );
    }
}
