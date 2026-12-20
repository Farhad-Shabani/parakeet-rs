#![cfg(feature = "ort")]

use parakeet_rs::{ExecutionConfig, ParakeetTDT, TimestampMode, Transcriber};
use std::path::PathBuf;

fn load_wav_16k_mono(path: &std::path::Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000);
    assert_eq!(spec.channels, 1);
    reader
        .samples::<i16>()
        .map(|s| s.expect("sample") as f32 / i16::MAX as f32)
        .collect()
}

#[test]
#[ignore = "requires local Parakeet TDT model and 16kHz mono WAV via PARAKEET_MODEL_DIR and PARAKEET_TEST_WAV"]
fn shared_encoder_decode_matches_transcribe_samples_plain_and_boosted() {
    let model_dir = PathBuf::from(std::env::var("PARAKEET_MODEL_DIR").expect("PARAKEET_MODEL_DIR"));
    let wav_path = PathBuf::from(std::env::var("PARAKEET_TEST_WAV").expect("PARAKEET_TEST_WAV"));
    let audio = load_wav_16k_mono(&wav_path);

    let env = parakeet_rs::ort::init().build().expect("ort env");
    let config = ExecutionConfig::new().with_environment(env);
    let mut tdt = ParakeetTDT::from_pretrained(&model_dir, Some(config)).expect("load model");
    let plain_full = tdt
        .transcribe_samples(audio.clone(), 16_000, 1, Some(TimestampMode::Tokens))
        .expect("plain transcribe_samples");

    let phrases = ["cargo dot toml", "clippy dot toml", "cargo dot lock"];
    tdt.set_hotwords(&phrases, 1.0);
    let boosted_full = tdt
        .transcribe_samples(audio.clone(), 16_000, 1, Some(TimestampMode::Tokens))
        .expect("boosted transcribe_samples");

    let encoded = tdt
        .encode_samples(audio, 16_000, 1)
        .expect("encode_samples");
    let plain_shared = tdt
        .decode_encoded(&encoded, None, Some(TimestampMode::Tokens))
        .expect("plain decode_encoded");
    let hw = tdt.build_hotwords(&phrases).expect("build_hotwords");
    let boosted_shared = tdt
        .decode_encoded(&encoded, Some((&hw, 1.0)), Some(TimestampMode::Tokens))
        .expect("boosted decode_encoded");

    assert_eq!(plain_shared.text, plain_full.text);
    assert_eq!(plain_shared.tokens.len(), plain_full.tokens.len());
    for (a, b) in plain_shared.tokens.iter().zip(&plain_full.tokens) {
        assert_eq!(a.text, b.text);
        assert_eq!(a.start, b.start);
        assert_eq!(a.end, b.end);
    }

    assert_eq!(boosted_shared.text, boosted_full.text);
    assert_eq!(boosted_shared.tokens.len(), boosted_full.tokens.len());
    for (a, b) in boosted_shared.tokens.iter().zip(&boosted_full.tokens) {
        assert_eq!(a.text, b.text);
        assert_eq!(a.start, b.start);
        assert_eq!(a.end, b.end);
    }

    // Lazy-fork pair decode must match both independent decodes bit-for-bit when a token flips,
    // and return None for the secondary decode when nothing flips.
    let (pair_plain, pair_boosted) = tdt
        .decode_encoded_pair(&encoded, None, (&hw, 1.0), Some(TimestampMode::Tokens))
        .expect("decode_encoded_pair");
    assert_eq!(pair_plain.text, plain_full.text);
    assert_eq!(pair_plain.tokens.len(), plain_full.tokens.len());
    if boosted_full.text != plain_full.text {
        let pair_boosted = pair_boosted.expect("diverging hotwords must fork");
        assert_eq!(pair_boosted.text, boosted_full.text);
        assert_eq!(pair_boosted.tokens.len(), boosted_full.tokens.len());
        for (a, b) in pair_boosted.tokens.iter().zip(&boosted_full.tokens) {
            assert_eq!(a.text, b.text);
            assert_eq!(a.start, b.start);
            assert_eq!(a.end, b.end);
        }
    }

    let unrelated = tdt
        .build_hotwords(&["xyzzyx", "qwertzuiop"])
        .expect("unrelated hotwords");
    let (same_plain, same_boosted) = tdt
        .decode_encoded_pair(
            &encoded,
            None,
            (&unrelated, 1.0),
            Some(TimestampMode::Tokens),
        )
        .expect("unrelated decode_encoded_pair");
    assert_eq!(same_plain.text, plain_full.text);
    assert!(same_boosted.is_none(), "unrelated phrases should not fork");
}
