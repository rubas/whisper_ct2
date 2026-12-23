//! Whisper feature extractor: reads `preprocessor_config.json` and turns
//! raw `f32` PCM into the `[feature_size, nb_max_frames]` log-mel chunks
//! `CTranslate2` consumes. Numerically matches
//! `faster_whisper.FeatureExtractor` (see `build_chunks`).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    // The STFT and mel-projection loops index multiple arrays in lockstep;
    // an `enumerate` rewrite is uglier than the explicit index loop.
    clippy::needless_range_loop
)]

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use std::f32::consts::PI;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use serde::Deserialize;

use crate::errors::invalid_request;
use crate::transcribe::MAX_FEATURE_BUFFER_BYTES;

const PREPROCESSOR_CONFIG_FILE: &str = "preprocessor_config.json";

/// Parsed `preprocessor_config.json` plus the (possibly synthesised) mel
/// filterbank used to produce log-mel features.
#[derive(Debug)]
pub(crate) struct Preprocessor {
    pub(crate) feature_size: usize,
    pub(crate) hop_length: usize,
    pub(crate) n_fft: usize,
    pub(crate) n_samples: usize,
    pub(crate) nb_max_frames: usize,
    pub(crate) sampling_rate: usize,
    /// One row per mel bin, one weight per FFT bin.
    pub(crate) mel_filters: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct PreprocessorJson {
    feature_size: usize,
    hop_length: usize,
    n_fft: usize,
    n_samples: usize,
    nb_max_frames: usize,
    sampling_rate: usize,
    mel_filters: Option<Vec<Vec<f64>>>,
}

impl Preprocessor {
    pub(crate) fn load<P: AsRef<Path>>(model_dir: P) -> Result<Self> {
        let path = model_dir.as_ref().join(PREPROCESSOR_CONFIG_FILE);
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let aux: PreprocessorJson = serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("parsing {}", path.display()))?;

        // A corrupt converted-model directory must fail here, at load,
        // with the offending field named — not as an opaque panic
        // (divide by zero, out-of-bounds filterbank index) at the first
        // transcribe.
        for (field, value) in [
            ("feature_size", aux.feature_size),
            ("hop_length", aux.hop_length),
            ("n_fft", aux.n_fft),
            ("n_samples", aux.n_samples),
            ("nb_max_frames", aux.nb_max_frames),
            ("sampling_rate", aux.sampling_rate),
        ] {
            if value == 0 {
                return Err(anyhow!("{field} must be positive in {}", path.display()));
            }
        }

        // Whisper derives `nb_max_frames` from `n_samples`. A larger
        // `n_samples` would drop the audio past the last frame of each chunk.
        let frames = aux.n_samples / aux.hop_length;
        if aux.nb_max_frames != frames {
            return Err(anyhow!(
                "nb_max_frames {} must equal n_samples / hop_length = {frames} in {}",
                aux.nb_max_frames,
                path.display()
            ));
        }

        // The pad buffer of each chunk and the filterbank are allocated
        // before any request budget applies, and a failed allocation aborts
        // the VM instead of unwinding. A mel bin takes 4 bytes per `n_fft`
        // point, so with the 80 or 128 bins of a model the filterbank bound
        // also covers the window, FFT frame, and bin power of `build_chunks`.
        for (buffer, bytes) in [
            (
                "n_samples + 2 * (n_fft / 2) f32 padded chunk",
                aux.n_samples
                    .checked_add(aux.n_fft / 2 * 2)
                    .and_then(|n| n.checked_mul(size_of::<f32>())),
            ),
            (
                "feature_size x (n_fft / 2 + 1) f64 mel filterbank",
                aux.feature_size
                    .checked_mul(aux.n_fft / 2 + 1)
                    .and_then(|n| n.checked_mul(size_of::<f64>())),
            ),
        ] {
            if bytes.is_none_or(|b| b > MAX_FEATURE_BUFFER_BYTES) {
                return Err(anyhow!(
                    "{buffer} exceeds the {MAX_FEATURE_BUFFER_BYTES} byte cap in {}",
                    path.display()
                ));
            }
        }

        let mel_filters = if let Some(rows) = aux.mel_filters {
            let n_rows = rows.len();
            let n_cols = rows.first().map_or(0, Vec::len);
            let expected_rows = aux.feature_size;
            let expected_cols = aux.n_fft / 2 + 1;
            if (n_rows, n_cols) != (expected_rows, expected_cols) {
                return Err(anyhow!(
                    "mel_filters shape [{n_rows}, {n_cols}] does not match \
                     [feature_size, n_fft / 2 + 1] = [{expected_rows}, {expected_cols}] in {}",
                    path.display()
                ));
            }
            if let Some((i, row)) = rows.iter().enumerate().find(|(_, row)| row.len() != n_cols) {
                return Err(anyhow!(
                    "mel_filters row {i} has {} columns, expected n_fft / 2 + 1 = {n_cols} in {}",
                    row.len(),
                    path.display()
                ));
            }
            rows
        } else {
            filterbank(aux.sampling_rate, aux.n_fft, aux.feature_size)
        };

        Ok(Self {
            feature_size: aux.feature_size,
            hop_length: aux.hop_length,
            n_fft: aux.n_fft,
            n_samples: aux.n_samples,
            nb_max_frames: aux.nb_max_frames,
            sampling_rate: aux.sampling_rate,
            mel_filters,
        })
    }

    /// Splits `samples` into 30 s windows and produces one
    /// row-major `[feature_size, nb_max_frames]` log-mel buffer per window.
    ///
    /// Numerically matches `faster_whisper.FeatureExtractor` (librosa STFT
    /// with `center=True` and reflect padding) so the golden fixtures in
    /// `test/fixtures/mel_golden*/` pass element-wise. Each 30 s chunk
    /// is padded with `n_fft/2` reflected samples on each side, framed at
    /// `hop_length` with a Hann window, FFT'd, squared, mel-projected, and
    /// normalised with Whisper's
    /// `(max(log10(max(x,1e-10)), max_log-8) + 4)/4` curve, where
    /// `max_log` is the maximum over **all** chunks of the audio — the
    /// reference computes `log_spec.max()` once over the whole signal, so
    /// a near-silent window is floored against the loudest window of the
    /// audio rather than its own.
    ///
    /// Known deviation: chunks are STFT'd independently, so the first and
    /// last ~`n_fft / (2 * hop_length)` frames of interior chunks use
    /// reflected instead of real neighbouring samples, while the
    /// reference runs one continuous STFT and slices. The golden tests
    /// trim those edge frames.
    pub(crate) fn build_chunks(&self, samples: &[f32]) -> Result<Vec<Vec<f32>>> {
        if samples.is_empty() {
            return Err(anyhow!("samples buffer is empty"));
        }

        let window = hann_window(self.n_fft);
        let fft = self.fft();
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        let mut frame_buf = vec![Complex32::default(); self.n_fft];
        let pad = self.n_fft / 2;
        let n_freq = self.n_fft / 2 + 1;
        let mut power = vec![0.0_f64; n_freq];
        // Each mel row is a narrow triangle, so the projection sums only the
        // range from its first to its last non-zero weight. The skipped
        // terms are exact zeros, so the sums stay bit-identical.
        let bands: Vec<(usize, usize)> = self
            .mel_filters
            .iter()
            .map(|row| {
                let start = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let end = row.iter().rposition(|&w| w != 0.0).map_or(0, |k| k + 1);
                (start, end)
            })
            .collect();

        let mut out = Vec::new();
        let mut max_log = f32::NEG_INFINITY;
        for chunk in samples.chunks(self.n_samples) {
            let padded = reflect_pad_chunk(chunk, self.n_samples, pad);

            let mut mel_chunk = vec![0.0_f32; self.feature_size * self.nb_max_frames];
            for f in 0..self.nb_max_frames {
                let start = f * self.hop_length;
                let end = start + self.n_fft;
                if end > padded.len() {
                    break;
                }
                // A short clip is mostly zero padding, and its mel is already 0.
                if padded[start..end].iter().all(|&s| s == 0.0) {
                    continue;
                }
                for i in 0..self.n_fft {
                    frame_buf[i] = Complex32::new(padded[start + i] * window[i], 0.0);
                }
                fft.process_with_scratch(&mut frame_buf, &mut scratch);

                for (p, bin) in power.iter_mut().zip(&frame_buf) {
                    *p = f64::from(bin.re) * f64::from(bin.re)
                        + f64::from(bin.im) * f64::from(bin.im);
                }
                for (m, &(start, end)) in bands.iter().enumerate() {
                    let weights = &self.mel_filters[m][start..end];
                    let mut sum = 0.0_f64;
                    for (w, p) in weights.iter().zip(&power[start..end]) {
                        sum += w * p;
                    }
                    mel_chunk[m * self.nb_max_frames + f] = sum as f32;
                }
            }

            // Finite PCM (enforced at the NIF boundary) still overflows
            // the f32 mel power once amplitudes get far outside Whisper's
            // [-1.0, 1.0] contract. This is the last point corruption is
            // detectable: `log_mel` launders NaN into the mel floor and
            // would let garbage transcribe as silence.
            if mel_chunk.iter().any(|v| !v.is_finite()) {
                return Err(invalid_request(
                    "mel power overflowed f32; PCM amplitude is far outside \
                     the [-1.0, 1.0] contract",
                ));
            }

            max_log = max_log.max(log_mel(&mut mel_chunk));
            out.push(mel_chunk);
        }

        // The clamp floor is `whole-audio max - 8`, so scaling has to
        // wait until every chunk's max is in.
        for mel_chunk in &mut out {
            scale_log_mel(mel_chunk, max_log);
        }

        Ok(out)
    }

    fn fft(&self) -> Arc<dyn Fft<f32>> {
        FftPlanner::new().plan_fft_forward(self.n_fft)
    }

    /// Seconds per encoder output frame. Whisper's encoder downsamples mel
    /// frames by 2 (stride-2 conv), so each encoder frame covers
    /// `2 * hop_length / sampling_rate` seconds (0.02 s at 16 kHz / 160 hop).
    pub(crate) fn seconds_per_encoder_frame(&self) -> f32 {
        (2.0 * self.hop_length as f32) / self.sampling_rate as f32
    }
}

/// Triangular mel filters on the Slaney scale, each normalised to constant
/// area. Same values as `librosa.filters.mel`, which computed the
/// `mel_filters` that some `preprocessor_config.json` files carry.
fn filterbank(sampling_rate: usize, n_fft: usize, n_mels: usize) -> Vec<Vec<f64>> {
    // The scale is linear up to 1 kHz and logarithmic above.
    const HZ_PER_MEL: f64 = 200.0 / 3.0;
    const LOG_START_HZ: f64 = 1000.0;
    const LOG_START_MEL: f64 = LOG_START_HZ / HZ_PER_MEL;
    let log_step = 6.4_f64.ln() / 27.0;

    let nyquist = sampling_rate as f64 / 2.0;
    let max_mel = if nyquist < LOG_START_HZ {
        nyquist / HZ_PER_MEL
    } else {
        LOG_START_MEL + (nyquist / LOG_START_HZ).ln() / log_step
    };
    let mel_step = max_mel / (n_mels + 1) as f64;
    // Filter `m` rises from edge `m`, peaks at `m + 1`, and ends at `m + 2`.
    let edges: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let mel = mel_step * i as f64;
            if mel < LOG_START_MEL {
                HZ_PER_MEL * mel
            } else {
                LOG_START_HZ * (log_step * (mel - LOG_START_MEL)).exp()
            }
        })
        .collect();

    let bin_hz = sampling_rate as f64 / n_fft as f64;
    edges
        .windows(3)
        .map(|edge| {
            let norm = 2.0 / (edge[2] - edge[0]);
            (0..=n_fft / 2)
                .map(|k| {
                    let hz = bin_hz * k as f64;
                    let rise = (hz - edge[0]) / (edge[1] - edge[0]);
                    let fall = (edge[2] - hz) / (edge[2] - edge[1]);
                    rise.min(fall).clamp(0.0, 1.0) * norm
                })
                .collect()
        })
        .collect()
}

/// Pads one chunk for the centred STFT: `n_fft/2` reflected samples on
/// each side of a chunk zero-extended to `n_samples`, so every output
/// gets the full `nb_max_frames` — faster-whisper zero-pads the tail the
/// same way. Matches `np.pad(..., mode='reflect')` on the zero-padded
/// array: a left reflection that reaches past the chunk's data reads the
/// zero region (relevant only for chunks of `<= pad` samples), and the
/// trailing pad reflects whatever sits at the body's end, zeros included.
fn reflect_pad_chunk(chunk: &[f32], n_samples: usize, pad: usize) -> Vec<f32> {
    let mut padded = vec![0.0_f32; n_samples + 2 * pad];
    for i in 0..pad {
        let src = pad - i;
        padded[i] = if src < chunk.len() { chunk[src] } else { 0.0 };
    }
    padded[pad..pad + chunk.len()].copy_from_slice(chunk);
    let body_end = pad + n_samples;
    for i in 0..pad {
        let src = body_end.saturating_sub(2 + i);
        padded[body_end + i] = padded[src];
    }
    padded
}

/// Periodic Hann window of length `n` (numpy's `np.hanning`-style endpoints).
fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos()))
        .collect()
}

/// First half of the Whisper log-mel normalisation: `log10(max(x, 1e-10))`
/// in place. Returns the chunk's max log value; `build_chunks` folds the
/// maxes of every chunk into the whole-audio max that [`scale_log_mel`]
/// floors against.
fn log_mel(mel: &mut [f32]) -> f32 {
    let mut max_log = f32::NEG_INFINITY;
    for v in mel.iter_mut() {
        let log = v.max(1e-10).log10();
        *v = log;
        if log > max_log {
            max_log = log;
        }
    }
    max_log
}

/// Second half: `(max(x, max_log - 8) + 4) / 4`, with `max_log` the max
/// over the whole audio (faster-whisper / OpenAI Whisper compute
/// `log_spec.max()` globally, not per 30 s window).
fn scale_log_mel(mel: &mut [f32], max_log: f32) {
    let floor = max_log - 8.0;
    for v in mel.iter_mut() {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Workspace-relative path to a checked-in golden mel fixture.
    /// Generated by `tools/mel-reference/generate.py`. Pinned to the
    /// faster-whisper FeatureExtractor at fixture-generation time.
    fn fixture_dir(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("test")
            .join("fixtures")
            .join(name)
    }

    fn read_f32_le(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("fixture file");
        assert!(bytes.len().is_multiple_of(4), "fixture not 4-byte aligned");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    #[test]
    fn build_chunks_rejects_mel_power_overflow() {
        // f32::MAX-scale samples overflow the FFT into ±inf/NaN mel
        // power. Without this rejection `log_mel` would flush the NaN to
        // the silence floor and corrupted audio would transcribe as
        // {:ok, ...} with garbage text.
        let preprocessor = tiny_preprocessor();
        let samples = vec![f32::MAX; 64];
        let err = preprocessor
            .build_chunks(&samples)
            .expect_err("mel power overflow must be rejected");
        assert_eq!(
            crate::errors::kind_from_chain(&err),
            Some("invalid_request")
        );
        assert!(format!("{err:#}").contains("amplitude"));
    }

    #[test]
    fn seconds_per_encoder_frame_matches_whisper_default() {
        let preprocessor = Preprocessor {
            feature_size: 80,
            hop_length: 160,
            n_fft: 400,
            n_samples: 480_000,
            nb_max_frames: 3_000,
            sampling_rate: 16_000,
            mel_filters: vec![vec![0.0; 201]; 80],
        };
        // 2 * 160 / 16_000 = 0.02 s. Hard-coded here to catch a
        // regression in either the formula or the assumed defaults.
        let dt = preprocessor.seconds_per_encoder_frame();
        assert!((dt - 0.02).abs() < 1e-9, "got {dt}");
    }

    /// Element-wise comparison of one mel window against its reference
    /// slice, skipping `trim` frames at each edge (chunk-edge frames use
    /// reflected instead of neighbouring samples — the known deviation
    /// documented on `build_chunks`).
    fn assert_chunk_matches_reference(
        mel: &[f32],
        reference: &[f32],
        feature_size: usize,
        n_frames: usize,
    ) {
        assert_eq!(mel.len(), feature_size * n_frames);
        assert_eq!(reference.len(), mel.len());

        // Mel layout is `[feature_size, n_frames]` row-major, so the
        // stride along the frame axis is 1. `mel[bin * n_frames + f]`
        // gives bin `bin` at frame `f`.
        //
        // faster-whisper's librosa STFT uses `center=True` with reflect
        // padding over the continuous signal, so the first and last
        // ~`n_fft / (2 * hop_length)` frames of each window have no
        // per-chunk equivalent and must be excluded. At n_fft=400,
        // hop=160 that's ~1 frame either side; we trim 2 to be safe.
        let trim = 2_usize;
        let mut overall_max = 0.0_f64;
        let mut overall_sumsq = 0.0_f64;
        let mut counted = 0_usize;
        for f in trim..(n_frames - trim) {
            for bin in 0..feature_size {
                let idx = bin * n_frames + f;
                let d = f64::from(mel[idx] - reference[idx]).abs();
                if d > overall_max {
                    overall_max = d;
                }
                overall_sumsq += d * d;
                counted += 1;
            }
        }
        let overall_rms = (overall_sumsq / counted as f64).sqrt();

        // Tolerances: per-element max < 0.05 (mel values normalise to
        // ~[-1, 1] after `norm_mel`, so 5 % is a hard fail), and RMS
        // across all interior frames < 0.005. A wrong filterbank or
        // power-vs-magnitude bug pushes both into the 0.1+ range.
        assert!(
            overall_max < 0.05,
            "mel max-abs delta {overall_max:.4} exceeds 0.05 — \
             likely filterbank or STFT scaling drift"
        );
        assert!(
            overall_rms < 0.005,
            "mel RMS delta {overall_rms:.6} exceeds 0.005 — \
             likely a systemic preprocessor parity issue"
        );
    }

    #[test]
    fn filterbank_matches_the_filters_of_the_golden_config() {
        let golden = Preprocessor::load(fixture_dir("mel_golden")).expect("load config");
        let own = filterbank(golden.sampling_rate, golden.n_fft, golden.feature_size);
        assert_eq!(own.len(), golden.mel_filters.len());
        for (own_row, golden_row) in own.iter().zip(&golden.mel_filters) {
            assert_eq!(own_row.len(), golden_row.len());
            for (a, b) in own_row.iter().zip(golden_row) {
                assert!((a - b).abs() < 1e-8, "got {a}, expected {b}");
            }
        }
    }

    #[test]
    fn build_chunks_matches_faster_whisper_golden_mel() {
        let dir = fixture_dir("mel_golden");
        let preprocessor = Preprocessor::load(&dir).expect("load preprocessor config");
        let samples = read_f32_le(&dir.join("input.pcm_f32"));
        let reference = read_f32_le(&dir.join("mel.f32"));

        let chunks = preprocessor
            .build_chunks(&samples)
            .expect("build_chunks succeeds");
        assert_eq!(chunks.len(), 1, "fixture is a single 30 s window");
        assert_chunk_matches_reference(
            &chunks[0],
            &reference,
            preprocessor.feature_size,
            preprocessor.nb_max_frames,
        );
    }

    #[test]
    fn build_chunks_matches_faster_whisper_golden_mel_multichunk() {
        // Two-window fixture (3 s windows): a loud first window and a
        // near-silent partial second window (1 s of quiet tone + zero
        // pad). Pins the whole-audio normalisation max — the quiet
        // window must be floored against the loud window's max, not its
        // own — and the tail zero-pad path; the single-window fixture
        // can see neither.
        let dir = fixture_dir("mel_golden_multichunk");
        let preprocessor = Preprocessor::load(&dir).expect("load preprocessor config");
        let samples = read_f32_le(&dir.join("input.pcm_f32"));
        let reference = read_f32_le(&dir.join("mel.f32"));

        let chunks = preprocessor
            .build_chunks(&samples)
            .expect("build_chunks succeeds");
        assert_eq!(chunks.len(), 2, "fixture spans two windows");
        let window_len = preprocessor.feature_size * preprocessor.nb_max_frames;
        assert_eq!(reference.len(), 2 * window_len);
        for (k, chunk) in chunks.iter().enumerate() {
            assert_chunk_matches_reference(
                chunk,
                &reference[k * window_len..(k + 1) * window_len],
                preprocessor.feature_size,
                preprocessor.nb_max_frames,
            );
        }
    }

    fn tiny_preprocessor() -> Preprocessor {
        Preprocessor {
            feature_size: 2,
            hop_length: 4,
            n_fft: 8,
            n_samples: 64,
            nb_max_frames: 16,
            sampling_rate: 16,
            mel_filters: vec![vec![1.0; 5]; 2],
        }
    }

    #[test]
    fn build_chunks_normalises_against_the_whole_audio_max() {
        let preprocessor = tiny_preprocessor();

        // Chunk 1 carries signal; chunk 2 is pure silence.
        let mut samples = vec![0.0_f32; 128];
        for (i, v) in samples.iter_mut().take(64).enumerate() {
            *v = 0.5 * (i as f32 * 0.7).sin();
        }

        let chunks = preprocessor.build_chunks(&samples).expect("build_chunks");
        assert_eq!(chunks.len(), 2);

        let loud_max = chunks[0].iter().copied().fold(f32::NEG_INFINITY, f32::max);

        // Every silent-chunk value sits at the clamp floor, which derives
        // from the WHOLE-audio max: scaled floor = loud max - 8/4 =
        // loud max - 2. Per-chunk normalisation (the old behaviour)
        // floors silence against its own max instead, pinning it at
        // (-10 + 4) / 4 = -1.5 regardless of the rest of the audio.
        let first = chunks[1][0];
        assert!(
            chunks[1].iter().all(|v| (v - first).abs() < 1e-6),
            "silent chunk must be uniformly floored, got non-uniform values"
        );
        assert!(
            (first - (loud_max - 2.0)).abs() < 1e-5,
            "silent-chunk floor {first} must be loud-chunk max {loud_max} - 2.0"
        );
    }

    #[test]
    fn build_chunks_floors_a_mel_row_whose_filter_is_all_zero() {
        // An all-zero row has an empty band: its mel power is 0.0, which
        // scales to the whole-audio floor, loud max - 2.0.
        let mut preprocessor = tiny_preprocessor();
        preprocessor.mel_filters[1].fill(0.0);
        let samples: Vec<f32> = (0..64).map(|i| 0.5 * (i as f32 * 0.7).sin()).collect();

        let chunks = preprocessor.build_chunks(&samples).expect("build_chunks");
        let loud_max = chunks[0].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in &chunks[0][preprocessor.nb_max_frames..] {
            assert!(
                (v - (loud_max - 2.0)).abs() < 1e-6,
                "got {v}, max {loud_max}"
            );
        }
    }

    #[test]
    fn build_chunks_band_projection_equals_the_dense_projection_bit_for_bit() {
        // Rows whose first or last non-zero weight sits on a band edge:
        // one bin at DC, one bin at Nyquist, both edges, and an interior
        // band. A band that drops an edge weight changes these sums.
        let mut preprocessor = tiny_preprocessor();
        preprocessor.feature_size = 4;
        preprocessor.mel_filters = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.5, 0.0, 0.0, 0.0, 0.25],
            vec![0.0, 0.3, 0.7, 0.0, 0.0],
        ];
        let samples: Vec<f32> = (0..64)
            .map(|i| 0.3 + 0.2 * (-1.0_f32).powi(i) + 0.4 * (i as f32 * 0.7).sin())
            .collect();

        let window = hann_window(preprocessor.n_fft);
        let fft = preprocessor.fft();
        let padded = reflect_pad_chunk(&samples, preprocessor.n_samples, preprocessor.n_fft / 2);
        let mut dense = vec![0.0_f32; 4 * preprocessor.nb_max_frames];
        for f in 0..preprocessor.nb_max_frames {
            let start = f * preprocessor.hop_length;
            let mut frame: Vec<Complex32> = (0..preprocessor.n_fft)
                .map(|i| Complex32::new(padded[start + i] * window[i], 0.0))
                .collect();
            fft.process(&mut frame);
            for (m, row) in preprocessor.mel_filters.iter().enumerate() {
                let mut sum = 0.0_f64;
                for (w, bin) in row.iter().zip(&frame) {
                    sum += w
                        * (f64::from(bin.re) * f64::from(bin.re)
                            + f64::from(bin.im) * f64::from(bin.im));
                }
                dense[m * preprocessor.nb_max_frames + f] = sum as f32;
            }
        }
        let max_log = log_mel(&mut dense);
        scale_log_mel(&mut dense, max_log);

        let chunks = preprocessor.build_chunks(&samples).expect("build_chunks");
        assert_eq!(chunks, vec![dense]);
    }

    #[test]
    fn reflect_pad_chunk_mirrors_edges_without_repeating_them() {
        // np.pad 'reflect' convention: the edge sample itself is not
        // repeated. Left pad reads chunk[pad], .., chunk[1]; the body is
        // zero-extended to n_samples; the trailing pad mirrors the body
        // end (zeros included).
        let chunk = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let padded = reflect_pad_chunk(&chunk, 8, 4);
        assert_eq!(&padded[..4], &[5.0, 4.0, 3.0, 2.0]);
        assert_eq!(&padded[4..10], &chunk);
        assert_eq!(&padded[10..12], &[0.0, 0.0]);
        assert_eq!(&padded[12..], &[0.0, 6.0, 5.0, 4.0]);
    }

    #[test]
    fn reflect_pad_chunk_reflects_into_zeros_for_tiny_chunks() {
        // A chunk of <= pad samples reflects past its own data into the
        // zero-extended region — np.pad 'reflect' on the zero-padded
        // array reads zeros there. The old clamp duplicated the chunk's
        // last sample instead, injecting spurious energy into the
        // leading frames of sub-12.5 ms audio.
        let padded = reflect_pad_chunk(&[0.5], 8, 4);
        assert_eq!(&padded[..5], &[0.0, 0.0, 0.0, 0.0, 0.5]);

        let padded = reflect_pad_chunk(&[1.0, 2.0, 3.0], 8, 4);
        assert_eq!(&padded[..4], &[0.0, 0.0, 3.0, 2.0]);
    }

    fn write_config(dir: &std::path::Path, json: &str) {
        std::fs::write(dir.join(PREPROCESSOR_CONFIG_FILE), json).expect("write config");
    }

    fn base_config() -> serde_json::Value {
        serde_json::json!({
            "feature_size": 2,
            "hop_length": 4,
            "n_fft": 8,
            "n_samples": 64,
            "nb_max_frames": 16,
            "sampling_rate": 16,
        })
    }

    #[test]
    fn load_rejects_zero_numeric_fields_naming_the_field() {
        // Zero values panic later (slice::chunks(0), divide by zero) and
        // would surface as an opaque :nif_panic at the first transcribe;
        // the load error must name the bad field instead.
        for field in [
            "feature_size",
            "hop_length",
            "n_fft",
            "n_samples",
            "nb_max_frames",
            "sampling_rate",
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let mut config = base_config();
            config[field] = serde_json::json!(0);
            write_config(dir.path(), &config.to_string());

            let err = Preprocessor::load(dir.path()).expect_err("zero field must fail at load");
            let msg = format!("{err:#}");
            assert!(msg.contains(field), "error must name {field}, got: {msg}");
        }
    }

    #[test]
    fn load_rejects_nb_max_frames_other_than_n_samples_over_hop_length() {
        // 128 / 4 = 32 frames, but only 16 are configured: each chunk
        // would silently drop its second half.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = base_config();
        config["n_samples"] = serde_json::json!(128);
        write_config(dir.path(), &config.to_string());

        let err = Preprocessor::load(dir.path()).expect_err("frame mismatch must fail at load");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("nb_max_frames 16 must equal n_samples / hop_length = 32"),
            "got: {msg}"
        );
    }

    #[test]
    fn load_rejects_buffers_over_the_feature_byte_cap_naming_the_buffer() {
        // Each config passes the zero and frame checks, so only the byte
        // cap stops it before the allocation.
        for (overrides, buffer) in [
            // 1.6e11 samples: a 640 GB pad buffer per chunk.
            (
                serde_json::json!({
                    "n_samples": 160_000_000_000_usize,
                    "hop_length": 10_000_000_000_usize,
                }),
                "padded chunk",
            ),
            // n_samples + 2 * (n_fft / 2) overflows usize.
            (
                serde_json::json!({"n_samples": usize::MAX, "hop_length": usize::MAX / 16}),
                "padded chunk",
            ),
            // 1e8 x 5 f64: a 4 GB synthesised filterbank.
            (
                serde_json::json!({"feature_size": 100_000_000}),
                "mel filterbank",
            ),
            // 2 x 2e8 f64: 3.2 GB.
            (serde_json::json!({"n_fft": 400_000_000}), "mel filterbank"),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let mut config = base_config();
            for (field, value) in overrides.as_object().expect("overrides object") {
                config[field] = value.clone();
            }
            write_config(dir.path(), &config.to_string());

            let err = Preprocessor::load(dir.path()).expect_err("oversized config must fail");
            let msg = format!("{err:#}");
            assert!(
                msg.contains(buffer) && msg.contains("byte cap"),
                "error must name the {buffer}, got: {msg}"
            );
        }
    }

    #[test]
    fn load_rejects_mel_filters_shape_mismatch() {
        // An undersized filterbank panics on out-of-bounds indexing in
        // the mel projection at transcribe time; the mismatch must be a
        // load error naming both shapes.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = base_config();
        // 2 rows x 4 cols, but n_fft/2 + 1 = 5 columns are required.
        config["mel_filters"] = serde_json::json!([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        write_config(dir.path(), &config.to_string());

        let err = Preprocessor::load(dir.path()).expect_err("shape mismatch must fail at load");
        let msg = format!("{err:#}");
        assert!(msg.contains("mel_filters"), "got: {msg}");
        assert!(
            msg.contains("[2, 4]") && msg.contains("[2, 5]"),
            "got: {msg}"
        );
    }

    #[test]
    fn load_rejects_ragged_mel_filters_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = base_config();
        // First row sets 5 columns; the second row is short.
        config["mel_filters"] =
            serde_json::json!([[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
        write_config(dir.path(), &config.to_string());

        let err = Preprocessor::load(dir.path()).expect_err("ragged rows must fail at load");
        assert!(format!("{err:#}").contains("mel_filters"));
    }

    #[test]
    fn load_rejects_ragged_mel_filters_rows_whose_lengths_balance_naming_the_row() {
        // Rows of 5, 4 and 6 total 15 = 3 x 5, so a flatten-and-reshape
        // would accept them and shift the coefficients across rows.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = base_config();
        config["feature_size"] = serde_json::json!(3);
        config["mel_filters"] = serde_json::json!([
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
        ]);
        write_config(dir.path(), &config.to_string());

        let err = Preprocessor::load(dir.path()).expect_err("balanced ragged rows must fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("mel_filters row 1 has 4 columns"),
            "got: {msg}"
        );
    }

    #[test]
    fn load_accepts_a_consistent_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = base_config();
        config["mel_filters"] = serde_json::json!(vec![vec![0.1_f64; 5]; 2]);
        write_config(dir.path(), &config.to_string());

        let preprocessor = Preprocessor::load(dir.path()).expect("consistent config loads");
        assert_eq!(preprocessor.mel_filters, vec![vec![0.1; 5]; 2]);
        assert_eq!(preprocessor.n_samples, 64);
    }
}
