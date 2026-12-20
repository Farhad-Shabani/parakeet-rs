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

pub(crate) type TdtDecodeOutput = (Vec<usize>, Vec<usize>, Vec<usize>);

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
    ) -> Result<TdtDecodeOutput> {
        self.decoder_joint
            .greedy_decode(&self.config, &self.suppressed, encoded, hotwords)
    }

    /// Decodes `encoded` with `primary` hotwords and forks a second decode with
    /// `secondary` layered on top of `primary` only if `secondary` changes a
    /// token. Returns `None` for the second pass when both decodes are identical.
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

    pub(crate) fn decode_configured(&mut self, encoded: &EncodedAudio) -> Result<TdtDecodeOutput> {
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
}

#[derive(Clone, Copy)]
struct BiasLayer<'a> {
    hotwords: &'a Hotwords,
    alpha: f32,
    state: usize,
}

impl<'a> BiasLayer<'a> {
    fn new(hotwords: &'a Hotwords, alpha: f32) -> Option<Self> {
        (alpha.is_finite() && alpha != 0.0).then_some(Self {
            hotwords,
            alpha,
            state: 0,
        })
    }

    fn bonuses(&self, len: usize) -> Vec<f32> {
        self.hotwords.bonuses(self.state, self.alpha, len)
    }

    fn advance(&mut self, token: usize) {
        self.state = self.hotwords.step(self.state, token).1;
    }

    fn stepped(&self, token: usize) -> Self {
        Self {
            state: self.hotwords.step(self.state, token).1,
            ..*self
        }
    }
}

enum Bias<'a> {
    None,
    Single(BiasLayer<'a>),
    Layered {
        primary: Option<BiasLayer<'a>>,
        secondary: BiasLayer<'a>,
    },
    Watching {
        primary: Option<BiasLayer<'a>>,
        secondary: BiasLayer<'a>,
    },
}

struct ForkedToken<'a> {
    token: usize,
    bias: Bias<'a>,
}

struct DecodeState<'a> {
    state_h: Array3<f32>,
    state_c: Array3<f32>,
    bias: Bias<'a>,
}

struct DecodeCursor<'a> {
    t: usize,
    emitted_tokens: usize,
    last_emitted_token: i32,
    state: DecodeState<'a>,
    tokens: Vec<usize>,
    frame_indices: Vec<usize>,
    durations: Vec<usize>,
}

impl<'a> DecodeCursor<'a> {
    fn new(blank_id: usize, bias: Bias<'a>) -> Self {
        Self {
            t: 0,
            emitted_tokens: 0,
            last_emitted_token: blank_id as i32,
            // States: (num_layers=2, batch=1, hidden_dim=640)
            state: DecodeState {
                state_h: Array3::<f32>::zeros((2, 1, 640)),
                state_c: Array3::<f32>::zeros((2, 1, 640)),
                bias,
            },
            tokens: Vec::new(),
            frame_indices: Vec::new(),
            durations: Vec::new(),
        }
    }

    fn into_output(self) -> TdtDecodeOutput {
        (self.tokens, self.frame_indices, self.durations)
    }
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
    /// the predicted duration, and an optional diverged secondary token when `state.bias` is
    /// watching. Updates LSTM state when emitting a non-blank token.
    fn joint_step<'a>(
        &mut self,
        params: &DecodeParams<'_>,
        frame: Array3<f32>,
        last_token: i32,
        state: &mut DecodeState<'a>,
    ) -> Result<(usize, usize, Option<ForkedToken<'a>>)> {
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
                let (token_id, duration_step, forked) =
                    choose_token(logits_data, params, &mut state.bias);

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
                Ok((token_id, duration_step, forked))
            }
            #[cfg(feature = "burn")]
            DecoderJoint::Burn(decoder) => {
                let step =
                    decoder.step(frame.view(), last_token, &state.state_h, &state.state_c)?;
                let (token_id, duration_step, forked) =
                    choose_token(&step.logits, params, &mut state.bias);
                if token_id != blank_id {
                    state.state_h = step.state_h;
                    state.state_c = step.state_c;
                }
                Ok((token_id, duration_step, forked))
            }
        }
    }

    fn greedy_decode(
        &mut self,
        config: &TDTModelConfig,
        suppressed: &[bool],
        encoded: &EncodedAudio,
        hotwords: Option<(&Hotwords, f32)>,
    ) -> Result<TdtDecodeOutput> {
        let blank_id = config.vocab_size - 1;
        let params = DecodeParams {
            vocab_size: config.vocab_size,
            suppressed,
        };
        let bias = hotwords
            .and_then(|(hw, alpha)| BiasLayer::new(hw, alpha))
            .map_or(Bias::None, Bias::Single);
        let cursor = DecodeCursor::new(blank_id, bias);
        let (output, _) = self.greedy_decode_from(&params, encoded, cursor)?;
        Ok(output)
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
        let params = DecodeParams {
            vocab_size: config.vocab_size,
            suppressed,
        };
        let primary_layer = primary.and_then(|(hw, alpha)| BiasLayer::new(hw, alpha));
        let Some(secondary_layer) = BiasLayer::new(secondary.0, secondary.1) else {
            let bias = primary_layer.map_or(Bias::None, Bias::Single);
            let (primary_out, _) =
                self.greedy_decode_from(&params, encoded, DecodeCursor::new(blank_id, bias))?;
            return Ok((primary_out, None));
        };
        let cursor = DecodeCursor::new(
            blank_id,
            Bias::Watching {
                primary: primary_layer,
                secondary: secondary_layer,
            },
        );
        let (primary_out, fork_cursor) = self.greedy_decode_from(&params, encoded, cursor)?;
        let secondary_out = match fork_cursor {
            Some(fork) => Some(self.greedy_decode_from(&params, encoded, *fork)?.0),
            None => None,
        };
        Ok((primary_out, secondary_out))
    }

    fn greedy_decode_from<'a>(
        &mut self,
        params: &DecodeParams<'_>,
        encoded: &EncodedAudio,
        mut cursor: DecodeCursor<'a>,
    ) -> Result<(TdtDecodeOutput, Option<Box<DecodeCursor<'a>>>)> {
        let encoder_out = &encoded.outputs;
        // encoder_out shape: [batch, encoder_dim, time]
        let encoder_dim = encoder_out.shape()[1];
        let time_steps = encoder_out.shape()[2];
        let blank_id = params.vocab_size - 1;
        let mut fork: Option<Box<DecodeCursor<'a>>> = None;

        // Frame-by-frame RNN-T/TDT greedy decoding
        while cursor.t < time_steps {
            // Get single encoder frame: slice [0, :, t] and reshape to [1, encoder_dim, 1]
            let frame = encoder_out.slice(ndarray::s![0, .., cursor.t]).to_owned();
            let frame_reshaped = frame
                .to_shape((1, encoder_dim, 1))
                .map_err(|e| Error::Model(format!("Failed to reshape frame: {e}")))?
                .to_owned();

            let (token_id, duration_step, forked) = self.joint_step(
                params,
                frame_reshaped,
                cursor.last_emitted_token,
                &mut cursor.state,
            )?;

            let (next_t, next_emitted) = advance_cursor(
                cursor.t,
                cursor.emitted_tokens,
                token_id,
                blank_id,
                duration_step,
            );

            if token_id != blank_id {
                if let Some(forked) = forked {
                    let mut alt_tokens = cursor.tokens.clone();
                    let mut alt_frames = cursor.frame_indices.clone();
                    let mut alt_durations = cursor.durations.clone();
                    alt_tokens.push(forked.token);
                    alt_frames.push(cursor.t);
                    alt_durations.push(duration_step);
                    fork = Some(Box::new(DecodeCursor {
                        t: next_t,
                        emitted_tokens: next_emitted,
                        last_emitted_token: forked.token as i32,
                        state: DecodeState {
                            state_h: cursor.state.state_h.clone(),
                            state_c: cursor.state.state_c.clone(),
                            bias: forked.bias,
                        },
                        tokens: alt_tokens,
                        frame_indices: alt_frames,
                        durations: alt_durations,
                    }));
                }
                cursor.tokens.push(token_id);
                cursor.frame_indices.push(cursor.t);
                cursor.durations.push(duration_step);
                cursor.last_emitted_token = token_id as i32;
            }
            cursor.t = next_t;
            cursor.emitted_tokens = next_emitted;
        }

        Ok((cursor.into_output(), fork))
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

#[cfg(test)]
fn choose(
    logits: &[f32],
    vocab_size: usize,
    suppressed: &[bool],
    hotwords: Option<(&Hotwords, f32)>,
    state: &mut usize,
) -> (usize, usize) {
    let params = DecodeParams {
        vocab_size,
        suppressed,
    };
    let mut bias = hotwords
        .and_then(|(hw, alpha)| {
            BiasLayer::new(hw, alpha).map(|mut layer| {
                layer.state = *state;
                layer
            })
        })
        .map_or(Bias::None, Bias::Single);
    let (token_id, duration_step, _) = choose_token(logits, &params, &mut bias);
    if let Bias::Single(layer) = bias {
        *state = layer.state;
    }
    (token_id, duration_step)
}

fn combine_bonus(primary: f32, secondary: f32) -> f32 {
    if primary > 0.0 && secondary > 0.0 {
        primary.max(secondary)
    } else if primary < 0.0 && secondary < 0.0 {
        primary.min(secondary)
    } else {
        primary + secondary
    }
}

fn pick_with_bonuses(
    non_blank: &[f32],
    bonuses: &[f32],
    suppressed: &[bool],
    fallback: usize,
) -> usize {
    let mut best: Option<(usize, f32)> = None;
    for (idx, (&logit, &bonus)) in non_blank.iter().zip(bonuses).enumerate() {
        if !suppressed.is_empty() && is_suppressed(suppressed, idx) {
            continue;
        }
        let val = logit + bonus;
        if best.is_none_or(|(_, best_val)| !val.is_nan() && (best_val.is_nan() || val > best_val)) {
            best = Some((idx, val));
        }
    }
    best.map_or(fallback, |(idx, _)| idx)
}

fn layered_bonuses(
    primary: Option<BiasLayer<'_>>,
    secondary: BiasLayer<'_>,
    len: usize,
) -> Vec<f32> {
    let mut secondary_bonuses = secondary.bonuses(len);
    if let Some(primary) = primary {
        let primary_bonuses = primary.bonuses(len);
        for (sec, pri) in secondary_bonuses.iter_mut().zip(primary_bonuses) {
            *sec = combine_bonus(pri, *sec);
        }
    }
    secondary_bonuses
}

/// Picks the next token and duration under `bias`. Blank stays blank, as in NeMo.
fn choose_token<'a>(
    logits: &[f32],
    params: &DecodeParams<'_>,
    bias: &mut Bias<'a>,
) -> (usize, usize, Option<ForkedToken<'a>>) {
    let blank_id = params.vocab_size - 1;
    let (raw_token, duration_step) = pick(logits, params.vocab_size, params.suppressed);
    if raw_token == blank_id {
        return (blank_id, duration_step, None);
    }
    let non_blank = &logits[..blank_id.min(logits.len())];

    match bias {
        Bias::None => (raw_token, duration_step, None),
        Bias::Single(layer) => {
            let bonuses = layer.bonuses(non_blank.len());
            let token_id = pick_with_bonuses(non_blank, &bonuses, params.suppressed, raw_token);
            layer.advance(token_id);
            (token_id, duration_step, None)
        }
        Bias::Layered { primary, secondary } => {
            let bonuses = layered_bonuses(*primary, *secondary, non_blank.len());
            let token_id = pick_with_bonuses(non_blank, &bonuses, params.suppressed, raw_token);
            if let Some(primary) = primary {
                primary.advance(token_id);
            }
            secondary.advance(token_id);
            (token_id, duration_step, None)
        }
        Bias::Watching { primary, secondary } => {
            let (primary_token, primary_bonuses) = match primary {
                Some(layer) => {
                    let bonuses = layer.bonuses(non_blank.len());
                    let token =
                        pick_with_bonuses(non_blank, &bonuses, params.suppressed, raw_token);
                    (token, Some(bonuses))
                }
                None => (raw_token, None),
            };
            let mut combined = secondary.bonuses(non_blank.len());
            if let Some(primary_bonuses) = primary_bonuses {
                for (sec, pri) in combined.iter_mut().zip(primary_bonuses) {
                    *sec = combine_bonus(pri, *sec);
                }
            }
            let secondary_token =
                pick_with_bonuses(non_blank, &combined, params.suppressed, raw_token);
            if secondary_token != primary_token {
                let fork_bias = Bias::Layered {
                    primary: primary.map(|layer| layer.stepped(secondary_token)),
                    secondary: secondary.stepped(secondary_token),
                };
                *bias = match *primary {
                    Some(layer) => Bias::Single(layer.stepped(primary_token)),
                    None => Bias::None,
                };
                return (
                    primary_token,
                    duration_step,
                    Some(ForkedToken {
                        token: secondary_token,
                        bias: fork_bias,
                    }),
                );
            }
            if let Some(primary) = primary {
                primary.advance(primary_token);
            }
            secondary.advance(primary_token);
            (primary_token, duration_step, None)
        }
    }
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
    fn watching_bias_forks_on_divergence_and_stops_watching() {
        let primary_hw = Hotwords::new(&[vec![0]]).unwrap();
        let secondary_hw = Hotwords::new(&[vec![1, 2]]).unwrap();
        let params = super::DecodeParams {
            vocab_size: 4,
            suppressed: &[],
        };
        let mut bias = super::Bias::Watching {
            primary: super::BiasLayer::new(&primary_hw, 1.0),
            secondary: super::BiasLayer::new(&secondary_hw, 1.5).unwrap(),
        };

        // Primary hotword flips token 0 at 1.0 in both passes -> no fork.
        let step0 = [0.6, -0.5, 1.0, 0.0, 0.1, 0.9];
        let (tok, dur, fork) = super::choose_token(&step0, &params, &mut bias);
        assert_eq!((tok, dur), (0, 1));
        assert!(fork.is_none());

        // Primary stays at 1.0 in secondary pass (0.6 + 1.0 < 1.8) -> no fork.
        let step0b = [0.6, -0.5, 1.8, 0.0, 0.1, 0.9];
        let (tok, dur, fork) = super::choose_token(&step0b, &params, &mut bias);
        assert_eq!((tok, dur), (2, 1));
        assert!(fork.is_none());

        // Token 1 wins without boosting -> no fork, secondary trie advances.
        let step1 = [0.2, 5.0, 0.1, 0.0, 0.1, 0.9];
        let (tok, dur, fork) = super::choose_token(&step1, &params, &mut bias);
        assert_eq!((tok, dur), (1, 1));
        assert!(fork.is_none());
        assert!(matches!(
            bias,
            super::Bias::Watching { secondary, .. } if secondary.state != 0
        ));

        // Blank stays blank -> no fork.
        let step2 = [0.1, 0.1, 0.1, 5.0, 0.1, 0.9];
        let (tok, dur, fork) = super::choose_token(&step2, &params, &mut bias);
        assert_eq!((tok, dur), (3, 1));
        assert!(fork.is_none());

        // Depth-2 secondary bonus flips token 0 -> token 2 and downgrades watching to single.
        let step3 = [2.5, 0.1, 1.0, 0.0, 0.9, 0.1];
        let (tok, dur, fork) = super::choose_token(&step3, &params, &mut bias);
        assert_eq!((tok, dur), (0, 0));
        let mut forked_bias = fork.expect("diverging secondary token must fork").bias;
        assert!(matches!(bias, super::Bias::Single(_)));
        assert!(matches!(forked_bias, super::Bias::Layered { .. }));

        // Layered pass keeps boosting primary tokens too.
        let step4 = [0.6, -0.5, 1.0, 0.0, 0.1, 0.9];
        let (tok, dur, fork) = super::choose_token(&step4, &params, &mut forked_bias);
        assert_eq!((tok, dur), (0, 1));
        assert!(fork.is_none());
    }

    #[test]
    fn overlapping_primary_and_secondary_phrases_take_max_instead_of_stacking() {
        let primary_hw = Hotwords::new(&[vec![0]]).unwrap();
        let secondary_hw = Hotwords::new(&[vec![0]]).unwrap();
        let params = super::DecodeParams {
            vocab_size: 4,
            suppressed: &[],
        };
        let mut bias = super::Bias::Layered {
            primary: super::BiasLayer::new(&primary_hw, 1.0),
            secondary: super::BiasLayer::new(&secondary_hw, 1.5).unwrap(),
        };

        // Token 0 gets max(1.0, 1.5) = 1.5, not 1.0 + 1.5 = 2.5, so 0.0 + 1.5 < 2.0.
        let logits = [0.0, 2.0, -1.0, -5.0, 0.1, 0.9];
        let (tok, _, _) = super::choose_token(&logits, &params, &mut bias);
        assert_eq!(tok, 1);

        // Non-finite alpha is treated as disabled rather than poisoning argmax.
        assert!(super::BiasLayer::new(&primary_hw, f32::NAN).is_none());
        assert!(super::BiasLayer::new(&primary_hw, f32::INFINITY).is_none());
    }
}
