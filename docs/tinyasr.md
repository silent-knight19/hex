# Telegram TinyASR Backend

Hex can optionally run Telegram's **TinyASR** models alongside `transcribe.cpp`
behind the **Labs › Telegram TinyASR** switch (`labs.tinyasr`, off by default,
macOS).

TinyASR is a zero-dependency, pure-Rust, Apache-2.0 speech recognition library
using heavily quantized INT4 Zipformer/Zapformer weights (~30–40 MB compressed
per language pack) with built-in Silero VAD, word-level timestamps, punctuation,
and optional `tinypar` paragraph formatting.

- Upstream library: https://github.com/dkaraush/tinyasr
- Model weights: https://huggingface.co/TelegramMessenger/TinyASR

## Included Models

| ID | Model | Languages | Download (`.gz`) | Unpacked |
| --- | --- | --- | ---: | ---: |
| `tinyasr_hi_mr_ur` | TinyASR Hindi / Marathi / Urdu | `hi` (inline English code-switching), `mr`, `ur` | 31.8 MB | 42.9 MB |
| `tinyasr_en_ru_uk` | TinyASR English / Russian / Ukrainian | `en`, `ru`, `uk` | 33.4 MB | 38.3 MB |

Shared helper files downloaded once into `<models_dir>/tinyasr/`:

- `silero_vad.onnx.gz` (1.9 MB compressed / 2.2 MB unpacked) — required VAD
- `tinypar.tpar.gz` (0.7 MB compressed / 0.8 MB unpacked) — optional paragraphing

All model URLs are pinned to Hugging Face revision
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` and carry hardcoded SHA-256 digests.

## Architecture

- **`src/tiny_asr.rs`** implements the `TinyAsr` adapter mirroring
  `src/apple_speech.rs`.
  - Downloads compressed files through `crate::net::download` (respecting
    system proxies, TLS roots, and `hf_endpoint`).
  - Verifies the `.gz` SHA-256 digest via `sha256_hex` before unpacking with
    `flate2::read::GzDecoder`.
  - Writes atomically via `.part` → verify → `.tmp` → rename inside a private
    directory (`app_paths::create_private_dir`).
  - Caches loaded `Arc<tinyasr::Models>` per `.tzf` filename and uses 4 CPU
    threads.
  - Emits `Transcript` with native word-level timestamps
    (`TimestampLevel::Word`), then applies Hex's post-transcription
    `correct_spellings_only` and `correct_sound_alikes_in` passes.
- **`ModelRuntime::TinyAsr(TinyAsrSpec)`** extends the model catalog without
  modifying `transcribe.cpp` or any GGUF path.
- **`Transcriber::TinyAsr(TinyAsr)`** integrates into the single-owner
  `TranscriptionEngine` thread on macOS, so dictation, meetings, annotations,
  history, search, file transcription, and `/control` work through the existing
  pipeline.
- **Override directory:** `HEX_TINYASR_MODELS_DIR` points the loader at an
  alternate directory of unpacked `.tzf`, `silero_vad.onnx`, and `tinypar.tpar`
  files (defaults to `<models_dir>/tinyasr`).

## Labs Gate & Safety

- Feature flag: `Feature::TinyAsr` / `labs.tinyasr` (default `false`).
- Hidden from the model picker and refused by `validate_where` while off.
- `off_refusal` prevents turning `labs.tinyasr` off while a TinyASR model is
  the active dictation model (matching `labs.parakeet_ultra`).
- Saved TinyASR selections are preserved by `TranscriptionModelId::is_labs_gated`.
- Registry key `labs.tinyasr` is exposed via `hex settings`.
- Published metadata lives in `site/src/labs.json`.
- Translations live across all 12 languages in `src/desktop/i18n/` (with
  French, Portuguese, and Russian placed in `src/desktop/i18n/tinyasr.rs` and
  wired through `src/desktop/i18n/screenshots.rs` to stay under the 1,500-line
  source cap).

## Known Trade-Offs & Follow-Ups

1. **Upstream Git repository size:** `dkaraush/tinyasr` commits ~1.36 GB of
   model weights in Git alongside the ~200 KB Rust crate. For long-term
   maintenance, a code-only crate release or mirror would avoid fetching weights
   during Cargo/Nix builds.
2. **Scope (macOS first):** This initial integration targets macOS behind
   `#[cfg(target_os = "macos")]`. Linux and Windows support can wire `TinyAsr`
   into `local_transcriber` in a follow-up PR.
3. **Offline full-context pass:** Currently uses `tinyasr::Transcription`
   (fast ~155× realtime on Apple Silicon with word timestamps). Live mid-hold
   streaming (`tinyasr::Session`), context biasing
   (`Transcription::set_context_phrases`), and automatic language detection
   (`tinylid`) are natural follow-ups.
