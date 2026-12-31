//! Local Telegram TinyASR backend (INT4 Zipformer/Zapformer, pure Rust).
//!
//! Downloads, SHA-256-verifies, and unpacks `.tzf`, `silero_vad.onnx`, and
//! optional `tinypar.tpar` into `<models_dir>/tinyasr` (or
//! `HEX_TINYASR_MODELS_DIR`), caching each loaded [`tinyasr::Models`] instance
//! across language switches.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use color_eyre::eyre::{Result, bail, eyre};
use flate2::read::GzDecoder;

use crate::transcription::definitions::TinyAsrSpec;
use crate::transcription::models::{
    ModelPreparationStage, TranscriptionSelection, models_dir, sha256_hex,
};
use crate::transcription::{Transcript, TranscriptSegment};

const DEFAULT_THREADS: usize = 4;
const TINYASR_REPO: &str = "TelegramMessenger/TinyASR";
const TINYASR_REV: &str = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239";

const VAD_FILE: &str = "silero_vad.onnx";
const VAD_BYTES: u64 = 2_204_103;
const VAD_GZ_FILE: &str = "silero_vad.onnx.gz";
const VAD_GZ_BYTES: u64 = 1_936_861;
const VAD_GZ_SHA256: &str = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13";

const PARA_FILE: &str = "tinypar.tpar";
const PARA_BYTES: u64 = 809_036;
const PARA_GZ_FILE: &str = "tinypar.tpar.gz";
const PARA_GZ_BYTES: u64 = 714_826;
const PARA_GZ_SHA256: &str = "cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50";

fn cache() -> &'static Mutex<HashMap<String, Arc<tinyasr::Models>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<tinyasr::Models>>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

pub fn tinyasr_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("HEX_TINYASR_MODELS_DIR") {
        return Ok(PathBuf::from(dir));
    }
    Ok(models_dir()?.join("tinyasr"))
}

pub fn is_installed(filename: &str) -> bool {
    let Ok(dir) = tinyasr_dir() else {
        return false;
    };
    dir.join(filename).is_file() && dir.join(VAD_FILE).is_file()
}

pub fn ensure_downloaded(
    spec: &TinyAsrSpec,
    canceled: &AtomicBool,
    downloaded_bytes: &AtomicU64,
    stage: &AtomicU8,
) -> Result<PathBuf> {
    let dir = tinyasr_dir()?;
    crate::app_paths::create_private_dir(&dir)?;

    download_and_unpack(
        &dir,
        spec.repository,
        spec.revision,
        spec.gz_filename,
        spec.gz_bytes,
        spec.gz_sha256,
        spec.filename,
        spec.bytes,
        canceled,
        Some(downloaded_bytes),
        stage,
    )?;
    download_and_unpack(
        &dir,
        TINYASR_REPO,
        TINYASR_REV,
        VAD_GZ_FILE,
        VAD_GZ_BYTES,
        VAD_GZ_SHA256,
        VAD_FILE,
        VAD_BYTES,
        canceled,
        None,
        stage,
    )?;
    if let Err(err) = download_and_unpack(
        &dir,
        TINYASR_REPO,
        TINYASR_REV,
        PARA_GZ_FILE,
        PARA_GZ_BYTES,
        PARA_GZ_SHA256,
        PARA_FILE,
        PARA_BYTES,
        canceled,
        None,
        stage,
    ) {
        if canceled.load(Ordering::Acquire) {
            return Err(err);
        }
        tracing::warn!(%err, "TinyASR tinypar download skipped");
    }

    Ok(dir.join(spec.filename))
}

#[allow(clippy::too_many_arguments)]
fn download_and_unpack(
    dir: &Path,
    repository: &str,
    revision: &str,
    gz_filename: &str,
    gz_bytes: u64,
    gz_sha256: &str,
    out_filename: &str,
    out_bytes: u64,
    canceled: &AtomicBool,
    progress: Option<&AtomicU64>,
    stage: &AtomicU8,
) -> Result<PathBuf> {
    let destination = dir.join(out_filename);
    if fs::metadata(&destination).is_ok_and(|meta| meta.len() == out_bytes) {
        if let Some(progress) = progress {
            progress.store(gz_bytes, Ordering::Relaxed);
        }
        return Ok(destination);
    }

    ModelPreparationStage::Downloading.store(stage);
    let endpoint = crate::transcription::hf_endpoint::endpoint();
    let url = format!("{endpoint}/{repository}/resolve/{revision}/models/{gz_filename}");
    let partial = dir.join(format!("{gz_filename}.part"));
    crate::net::download(
        &crate::net::Download {
            url: &url,
            user_agent: &format!("hex/{}", crate::VERSION),
            size: Some(gz_bytes),
            canceled: Some(canceled),
        },
        &partial,
        |bytes| {
            if let Some(progress) = progress {
                progress.store(bytes, Ordering::Relaxed);
            }
        },
    )?;

    ModelPreparationStage::Verifying.store(stage);
    let digest = sha256_hex(&partial, Some(canceled))?;
    if digest != gz_sha256 {
        let _ = fs::remove_file(&partial);
        bail!("checksum mismatch for {gz_filename}: expected {gz_sha256}, got {digest}");
    }

    let tmp_out = dir.join(format!("{out_filename}.tmp"));
    let mut decoder = GzDecoder::new(File::open(&partial)?);
    let mut output = File::create(&tmp_out)?;
    let written = io::copy(&mut decoder, &mut output)?;
    output.sync_all()?;
    drop(output);
    let _ = fs::remove_file(&partial);

    if written != out_bytes {
        let _ = fs::remove_file(&tmp_out);
        bail!("size mismatch for {out_filename}: expected {out_bytes} bytes, got {written}");
    }
    fs::rename(&tmp_out, &destination)?;
    Ok(destination)
}

pub struct TinyAsr {
    models: Arc<tinyasr::Models>,
    selection: TranscriptionSelection,
}

impl TinyAsr {
    pub fn load(filename: &str, selection: &TranscriptionSelection) -> Result<Self> {
        let mut guard = cache().lock().unwrap_or_else(|error| error.into_inner());
        let models = if let Some(existing) = guard.get(filename) {
            Arc::clone(existing)
        } else {
            let dir = tinyasr_dir()?;
            let asr_path = dir.join(filename);
            let vad_path = dir.join(VAD_FILE);
            if !asr_path.is_file() {
                return Err(eyre!(
                    "TinyASR model file not found: {}",
                    asr_path.display()
                ));
            }
            if !vad_path.is_file() {
                return Err(eyre!("TinyASR VAD file not found: {}", vad_path.display()));
            }
            let mut loaded = tinyasr::Models::load_file(&asr_path, &vad_path)
                .map_err(|err| eyre!("failed to load TinyASR model {filename}: {err}"))?;
            let para_path = dir.join(PARA_FILE);
            if para_path.is_file()
                && let Err(err) = loaded.set_para_file(Some(&para_path))
            {
                tracing::warn!(%err, path = %para_path.display(), "TinyASR tinypar disabled");
            }
            loaded.set_threads(DEFAULT_THREADS);
            let arc = Arc::new(loaded);
            guard.insert(filename.to_string(), Arc::clone(&arc));
            arc
        };

        let langs = models.langs();
        if !langs.iter().any(|l| *l == selection.language) {
            let base_match = langs
                .iter()
                .any(|l| l.split(['-', '_']).next() == Some(selection.language.as_str()));
            if !base_match {
                return Err(eyre!(
                    "TinyASR model {filename} does not support language '{}' (available: {})",
                    selection.language,
                    langs.join(", ")
                ));
            }
        }

        Ok(Self {
            models,
            selection: selection.clone(),
        })
    }

    pub fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        &self.selection == selection
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<Transcript> {
        let language = self.selection.language.clone();
        self.transcribe_in(samples, &language)
    }

    pub fn transcribe_in(&mut self, samples: &[f32], language: &str) -> Result<Transcript> {
        let mut runner = tinyasr::Transcription::new(&self.models, language, tinyasr::DEFAULT_BEAM)
            .map_err(|err| eyre!("TinyASR failed to start: {err}"))?;
        runner.push(samples);
        runner.finish();

        let mut text = String::new();
        let mut segments = Vec::new();
        let mut words = Vec::new();

        for piece in runner {
            if piece.is_empty() {
                continue;
            }
            let seg_start = (piece.first().map(|w| w.start).unwrap_or(0.0) * 1000.0).round() as i64;
            let seg_end = (piece.last().map(|w| w.end).unwrap_or(0.0) * 1000.0).round() as i64;
            let mut seg_text = String::new();

            for word in piece {
                let piece_txt = word.text.trim();
                if piece_txt.is_empty() {
                    continue;
                }
                if !seg_text.is_empty() && !word.join {
                    seg_text.push(' ');
                }
                seg_text.push_str(piece_txt);

                let start_ms = (word.start * 1000.0).round() as i64;
                let end_ms = (word.end * 1000.0).round() as i64;
                words.push(TranscriptSegment {
                    start_ms,
                    end_ms: end_ms.max(start_ms),
                    text: piece_txt.to_string(),
                });
            }

            if !seg_text.is_empty() {
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(&seg_text);
                segments.push(TranscriptSegment {
                    start_ms: seg_start,
                    end_ms: seg_end.max(seg_start),
                    text: seg_text,
                });
            }
        }

        let mut transcript = Transcript {
            text,
            segments,
            words,
        };
        crate::dictation::vocabulary::correct_spellings_only(&mut transcript);
        crate::dictation::vocabulary::correct_sound_alikes_in(
            &mut transcript,
            &self.selection.language,
        );
        Ok(transcript)
    }
}
