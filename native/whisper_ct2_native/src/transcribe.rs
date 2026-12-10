//! Core transcription flow driving `ct2rs_sys::Whisper`. `transcribe_many`
//! stacks every chunk of every audio into one batched `encode`+`generate`
//! call so multi-chunk and multi-audio inputs share a single encoder pass;
//! language auto-detection and the `align` of `word_timestamps` reuse the
//! same encoder output.

// `transcribe_many` is intentionally one long function — every step shares
// per-audio bookkeeping and splitting it costs clarity more than it saves.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use anyhow::{Context, Result, anyhow};
use ct2rs_sys::{Device, StorageView, Whisper, WhisperOptions};
use tokenizers::Tokenizer;

use crate::align::{AlignParams, ChunkAlignInput, DEFAULT_MEDIAN_FILTER_WIDTH, align_batch};
use crate::errors::{invalid_request, runtime_error};
use crate::preprocessor::Preprocessor;
use crate::tokens::{
    NO_TIMESTAMPS, PromptParts, SOT, STARTOFPREV, SpecialTokens, SubSegment, TRANSCRIBE,
    decode_ids, encode_plain, language_token, split_sub_segments, token_id,
};

/// Cap on total Whisper chunks encoded in one call. Because `transcribe_many`
/// runs one encoder pass across every chunk of every input and CTranslate2
/// leaves `FusedAttention` disabled on CPU and CUDA, encoder self-attention
/// materializes the full `[chunks, heads, 1500, 1500]` score tensor. On
/// `large` checkpoints (20 heads), that single tensor is 180,000,000 bytes
/// (~172 MiB) per chunk in f32 (85.8 MiB in f16). At 16 chunks (8 min of
/// 30 s windows), it stays at 2,880,000,000 bytes (~2.68 GiB in f32,
/// ~1.34 GiB in f16) and the first convolution output (`d_model = 1280`,
/// 3,000 frames, f32) stays at ~234 MiB, instead of hundreds of gigabytes at
/// the 2 GiB mel cap alone. Enforced by [`validate_feature_budget`] from
/// sample counts alone, before any PCM decode or mel allocation.
pub(crate) const MAX_ENCODER_CHUNKS: usize = 16;

/// Cap on the flat mel buffer (`total_chunks * n_mels * nb_max_frames` f32
/// elements), plus the per-chunk pad buffer and mel filterbank build in
/// `Preprocessor::load`. On standard Whisper configs (80 or 128 mel bins by
/// 3,000 frames), [`MAX_ENCODER_CHUNKS`] binds first (~15 MiB or ~23 MiB).
/// This byte cap still rejects oversized custom `preprocessor_config.json`
/// shapes inside [`validate_feature_budget`] from sample counts alone, before
/// any mel chunk is allocated.
pub(crate) const MAX_FEATURE_BUFFER_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Validates the projected chunk count and flat mel buffer against
/// [`MAX_ENCODER_CHUNKS`] and [`MAX_FEATURE_BUFFER_BYTES`] using sample counts
/// alone, so an oversized single audio or batch is rejected before any PCM
/// decode or mel allocation. The NIF layer calls this with `byte_len / 4` per
/// input. Returns the projected element count of the flat buffer.
pub(crate) fn validate_feature_budget(
    preprocessor: &Preprocessor,
    sample_lengths: impl IntoIterator<Item = usize>,
) -> Result<usize> {
    let n_mels = preprocessor.feature_size;
    let chunk_length = preprocessor.nb_max_frames;
    let mut total_chunks: usize = 0;
    for samples_len in sample_lengths {
        total_chunks = total_chunks
            .checked_add(samples_len.div_ceil(preprocessor.n_samples))
            .ok_or_else(|| invalid_request("batch chunk count overflows usize"))?;
    }
    if total_chunks > MAX_ENCODER_CHUNKS {
        return Err(invalid_request(format!(
            "batch chunk count {total_chunks} exceeds {MAX_ENCODER_CHUNKS} chunk cap; \
             split the input into smaller calls"
        )));
    }
    let elements = total_chunks
        .checked_mul(n_mels)
        .and_then(|n| n.checked_mul(chunk_length));
    let bytes = elements.and_then(|n| n.checked_mul(std::mem::size_of::<f32>()));
    match bytes {
        Some(b) if b > MAX_FEATURE_BUFFER_BYTES => Err(invalid_request(format!(
            "batch feature buffer {b} bytes exceeds {MAX_FEATURE_BUFFER_BYTES} byte cap; \
             split the input into smaller transcribe_batch calls"
        ))),
        None => Err(invalid_request(format!(
            "batch feature buffer size overflows usize \
             (total_chunks={total_chunks}, n_mels={n_mels}, chunk_length={chunk_length})"
        ))),
        Some(_) => Ok(elements.expect("bytes is Some only when elements is")),
    }
}

/// Request knobs for one transcribe call (applies to every audio in a batch).
pub(crate) struct TranscribeRequest {
    pub(crate) language: Option<String>,
    pub(crate) with_timestamps: bool,
    pub(crate) initial_prompt: Option<String>,
    pub(crate) prefix: Option<String>,
    pub(crate) word_timestamps: bool,
    pub(crate) options: WhisperOptions,
}

/// One word with absolute time span.
pub(crate) struct WordResult {
    pub(crate) text: String,
    pub(crate) start: f32,
    pub(crate) end: f32,
    pub(crate) probability: f32,
}

/// One `<|t_start|> text <|t_end|>` segment.
pub(crate) struct SegmentResult {
    pub(crate) text: String,
    pub(crate) start: f32,
    pub(crate) end: f32,
    pub(crate) no_speech_prob: f32,
    pub(crate) avg_logprob: f32,
    pub(crate) tokens: Vec<u32>,
    pub(crate) words: Option<Vec<WordResult>>,
}

/// Full transcription of one audio.
pub(crate) struct TranscriptionResult {
    pub(crate) language: String,
    pub(crate) duration_s: f32,
    pub(crate) segments: Vec<SegmentResult>,
}

/// Per-chunk state shared between the parse, align, and materialise
/// passes. Keeping all three fields together prevents the parallel-vec
/// indexing the original implementation had to do by hand.
#[derive(Default)]
struct ChunkState {
    sub_segments: Vec<SubSegment>,
    offset_s: f32,
    num_frames: usize,
}

/// Transcribes a single audio.
pub(crate) fn transcribe_one(
    whisper: &Whisper,
    tokenizer: &Tokenizer,
    preprocessor: &Preprocessor,
    specials: &SpecialTokens,
    samples: &[f32],
    request: &TranscribeRequest,
) -> Result<TranscriptionResult> {
    let results = transcribe_many(
        whisper,
        tokenizer,
        preprocessor,
        specials,
        &[samples],
        request,
    )?;
    results
        .into_iter()
        .next()
        .ok_or_else(|| runtime_error("transcribe_many returned no results"))
}

/// Transcribes multiple audios in a single batched `generate` call.
/// Language detection (when not pinned) reads the first chunk of each audio
/// from the same encoder output.
pub(crate) fn transcribe_many(
    whisper: &Whisper,
    tokenizer: &Tokenizer,
    preprocessor: &Preprocessor,
    specials: &SpecialTokens,
    audios: &[&[f32]],
    request: &TranscribeRequest,
) -> Result<Vec<TranscriptionResult>> {
    if audios.is_empty() {
        return Ok(Vec::new());
    }

    let projected_elements =
        validate_feature_budget(preprocessor, audios.iter().map(|samples| samples.len()))?;

    // A pinned language fails fast, before the mel and encoder work.
    // `None` means detect it from the encoder output.
    let multilingual = whisper.is_multilingual();
    let pinned_language = match &request.language {
        Some(lang) => {
            reject_non_english_on_en_checkpoint(multilingual, lang)?;
            let token = language_token(tokenizer, lang)
                .map_err(|_| invalid_request(format!("invalid language code: {lang}")))?;
            Some(token)
        }
        // English-only checkpoints (`*.en`) always transcribe English.
        None if !multilingual => Some("<|en|>".to_owned()),
        None => None,
    };

    let mut chunk_counts: Vec<usize> = Vec::with_capacity(audios.len());
    let mut per_audio_duration: Vec<f32> = Vec::with_capacity(audios.len());

    // Finiteness needs no re-check here: the NIF boundary rejects
    // non-finite PCM and `build_chunks` rejects mel power overflow, so
    // every value in these chunks is already known finite.
    let mut flat: Vec<f32> = Vec::with_capacity(projected_elements);
    for samples in audios {
        let chunks = preprocessor
            .build_chunks(samples)
            .context("building mel chunks")?;
        if chunks.is_empty() {
            return Err(invalid_request("audio produced no mel chunks"));
        }
        for chunk in &chunks {
            let slice = chunk
                .as_slice()
                .ok_or_else(|| runtime_error("mel chunk not contiguous"))?;
            flat.extend_from_slice(slice);
        }
        chunk_counts.push(chunks.len());
        per_audio_duration.push(samples.len() as f32 / preprocessor.sampling_rate as f32);
    }

    let chunk_offsets = compute_chunk_offsets(&chunk_counts);
    let total_chunks: usize = chunk_counts.iter().sum();
    let n_mels = preprocessor.feature_size;
    let chunk_length = preprocessor.nb_max_frames;

    let features = StorageView::new(
        &[total_chunks, n_mels, chunk_length],
        &mut flat,
        Device::CPU,
    )
    .map_err(|e| anyhow!("StorageView::new failed: {e}"))?;

    // faster-whisper prepends a space before tokenising both initial_prompt
    // and prefix so the first BPE token carries the leading-space marker.
    // Skipping it leaves the model wedged between a "continuation" subword
    // and the SOT block, which empties the output on certain prompts.
    let initial_prompt_tokens = match &request.initial_prompt {
        Some(text) if !text.trim().is_empty() => {
            encode_plain(tokenizer, &format!(" {}", text.trim()))?
        }
        _ => Vec::new(),
    };
    let prefix_tokens = match &request.prefix {
        Some(text) if !text.trim().is_empty() => {
            encode_plain(tokenizer, &format!(" {}", text.trim()))?
        }
        _ => Vec::new(),
    };

    // Encode once; reuse for language detection, generate, and (optionally)
    // align. CTranslate2 skips its encoder for input that is already
    // encoded (`WhisperReplica::maybe_encode`).
    let encoder_output = whisper
        .encode(&features, false)
        .map_err(|e| anyhow!("Whisper::encode failed: {e}"))?;

    let per_audio_languages: Vec<String> = if let Some(token) = pinned_language {
        vec![token; audios.len()]
    } else {
        let detected = whisper
            .detect_language(&encoder_output)
            .map_err(|e| anyhow!("Whisper::detect_language failed: {e}"))?;
        if detected.len() != total_chunks {
            return Err(runtime_error(format!(
                "expected {total_chunks} language detection results, got {}",
                detected.len()
            )));
        }
        // Each audio takes the best candidate of its first chunk.
        chunk_offsets[..audios.len()]
            .iter()
            .map(|&first_chunk| {
                detected[first_chunk]
                    .first()
                    .map(|best| best.language.clone())
                    .ok_or_else(|| runtime_error("detect_language returned no candidates"))
            })
            .collect::<Result<_>>()?
    };

    let emit_timestamps = request.with_timestamps || request.word_timestamps;

    let mut prompts: Vec<Vec<String>> = Vec::with_capacity(total_chunks);
    for (audio_idx, &count) in chunk_counts.iter().enumerate() {
        let lang_token = &per_audio_languages[audio_idx];
        for _ in 0..count {
            let parts = PromptParts {
                sot: SOT,
                startofprev: STARTOFPREV,
                language_token: lang_token,
                transcribe: TRANSCRIBE,
                no_timestamps: NO_TIMESTAMPS,
                initial_prompt: &initial_prompt_tokens,
                prefix: &prefix_tokens,
                with_timestamps: emit_timestamps,
                multilingual,
                max_length: request.options.max_length,
            };
            prompts.push(parts.build());
        }
    }
    let prompt_refs: Vec<Vec<&str>> = prompts
        .iter()
        .map(|p| p.iter().map(String::as_str).collect())
        .collect();

    let mut opts = request.options.clone();
    opts.return_no_speech_prob = true;
    opts.return_scores = true;

    let generated = whisper
        .generate(&encoder_output, &prompt_refs, &opts)
        .map_err(|e| anyhow!("Whisper::generate failed: {e}"))?;
    if generated.len() != total_chunks {
        return Err(anyhow!(
            "expected {} generation results, got {}",
            total_chunks,
            generated.len()
        ));
    }

    let chunk_duration_s = preprocessor.n_samples as f32 / preprocessor.sampling_rate as f32;

    let mut chunk_state: Vec<ChunkState> = Vec::with_capacity(total_chunks);
    for (audio_idx, &count) in chunk_counts.iter().enumerate() {
        for within_audio_idx in 0..count {
            let chunk_offset_s = within_audio_idx as f32 * chunk_duration_s;
            let global_idx = chunk_offsets[audio_idx] + within_audio_idx;

            let token_ids = generated[global_idx]
                .sequences_ids
                .first()
                .ok_or_else(|| anyhow!("generation result missing first hypothesis"))?;
            let token_ids_u32: Vec<u32> = token_ids
                .iter()
                .map(|id| u32::try_from(*id).map_err(|_| anyhow!("token id {id} exceeds u32")))
                .collect::<Result<_>>()?;

            chunk_state.push(ChunkState {
                sub_segments: split_sub_segments(
                    &token_ids_u32,
                    specials.timestamp_begin,
                    chunk_content_duration_s(
                        audios[audio_idx].len(),
                        within_audio_idx,
                        preprocessor,
                    ),
                ),
                offset_s: chunk_offset_s,
                num_frames: encoder_frames_for_chunk(
                    audios[audio_idx].len(),
                    within_audio_idx,
                    preprocessor,
                ),
            });
        }
    }

    let words_per_chunk: Vec<Vec<Vec<crate::align::Word>>> = if request.word_timestamps {
        // sys::Whisper::align takes one start_sequence for the whole batch,
        // so every audio in the batch must share the same SOT block we
        // used at generate time. For multilingual auto-detect this means
        // every audio's detected language must match. `*.en` checkpoints
        // are pinned to English upstream.
        let language_token = if multilingual {
            uniform_align_language(&per_audio_languages)?
        } else {
            "<|en|>"
        };
        let align_start_sequence =
            build_align_start_sequence(tokenizer, specials, multilingual, language_token)?;

        let align_inputs: Vec<ChunkAlignInput<'_>> = chunk_state
            .iter()
            .map(|c| ChunkAlignInput {
                sub_segments: &c.sub_segments,
                chunk_offset_s: c.offset_s,
                num_frames: c.num_frames,
            })
            .collect();
        align_batch(
            whisper,
            tokenizer,
            &encoder_output,
            &align_inputs,
            &AlignParams {
                start_sequence: &align_start_sequence,
                language_token,
                seconds_per_frame: preprocessor.seconds_per_encoder_frame(),
                median_filter_width: DEFAULT_MEDIAN_FILTER_WIDTH,
            },
        )?
    } else {
        Vec::new()
    };

    // Materialise per-audio results.
    let mut output: Vec<TranscriptionResult> = Vec::with_capacity(audios.len());
    for audio_idx in 0..audios.len() {
        let mut segments: Vec<SegmentResult> = Vec::new();
        let global_range = chunk_offsets[audio_idx]..chunk_offsets[audio_idx + 1];

        for global_idx in global_range {
            let chunk = std::mem::take(&mut chunk_state[global_idx]);
            let chunk_offset_s = chunk.offset_s;
            let subs = chunk.sub_segments;
            let result = &generated[global_idx];
            // return_scores is forced on in the request, so a missing score
            // is a real bug — not something to paper over with 0.0.
            let score = *result.scores.first().ok_or_else(|| {
                anyhow!("ct2 generation result is missing scores despite return_scores=true")
            })?;
            let length_penalty = request.options.length_penalty;
            let avg_logprob = avg_logprob(score, result.sequences_ids[0].len(), length_penalty);

            for (sub_idx, sub) in subs.into_iter().enumerate() {
                // Keep the decoded spacing: the leading space marks a word
                // boundary, and CJK text has none. Elixir trims each
                // segment and joins the raw texts into the transcript.
                let text = decode_ids(tokenizer, &sub.text_token_ids)?;
                if text.trim().is_empty() {
                    continue;
                }
                // Check only what a segment encodes: an empty hypothesis
                // can have a non-finite score, but it yields no segment.
                let avg_logprob = finite("avg_logprob", avg_logprob).with_context(|| {
                    format!("decoder score {score} with length_penalty {length_penalty}")
                })?;
                let no_speech_prob = finite("no_speech_prob", result.no_speech_prob)?;
                let words = if request.word_timestamps {
                    let aligned_chunk = words_per_chunk.get(global_idx).ok_or_else(|| {
                        anyhow!(
                            "word_timestamps: alignment result missing for chunk {global_idx} \
                             (expected {total_chunks} chunks, got {})",
                            words_per_chunk.len()
                        )
                    })?;
                    let ws = aligned_chunk.get(sub_idx).ok_or_else(|| {
                        anyhow!(
                            "word_timestamps: alignment result missing for sub-segment \
                             {sub_idx} of chunk {global_idx} ({} sub-segments aligned)",
                            aligned_chunk.len()
                        )
                    })?;
                    Some(
                        ws.iter()
                            .map(|w| {
                                Ok(WordResult {
                                    text: w.text.clone(),
                                    start: w.start,
                                    end: w.end,
                                    probability: finite("word probability", w.probability)?,
                                })
                            })
                            .collect::<Result<Vec<_>>>()?,
                    )
                } else {
                    None
                };

                segments.push(SegmentResult {
                    text,
                    start: chunk_offset_s + sub.start_in_chunk,
                    end: chunk_offset_s + sub.end_in_chunk,
                    no_speech_prob,
                    avg_logprob,
                    tokens: sub.text_token_ids,
                    words,
                });
            }
        }

        let lang_token = &per_audio_languages[audio_idx];
        let language = lang_token
            .trim_start_matches("<|")
            .trim_end_matches("|>")
            .to_owned();

        output.push(TranscriptionResult {
            language,
            duration_s: per_audio_duration[audio_idx],
            segments,
        });
    }

    Ok(output)
}

/// Turns CTranslate2's hypothesis score into faster-whisper's
/// `avg_logprob`. CTranslate2 divides the cumulative log probability
/// (end-of-text included) by `seq_len ^ length_penalty`
/// (`decoding.cc::finalize_hypothesis_score`); faster-whisper undoes that
/// and divides by `seq_len + 1` (`transcribe.py`), so the value does not
/// depend on `:length_penalty`. The math runs in `f64` like Python's, so
/// `seq_len ^ length_penalty` does not overflow for large penalties.
fn avg_logprob(score: f32, seq_len: usize, length_penalty: f32) -> f32 {
    let seq_len = seq_len as f64;
    (f64::from(score) * seq_len.powf(f64::from(length_penalty)) / (seq_len + 1.0)) as f32
}

/// Passes a float derived from CTranslate2 output. Rustler encodes an `f32` with
/// `enif_make_double`, which raises `badarg` for NaN or infinity, so a
/// non-finite value becomes an `inference_error` here instead. Times and
/// durations need no check: they are integer counts times finite constants.
fn finite(name: &str, value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(anyhow!("{name} is not finite ({value})"))
    }
}

/// Builds the SOT block used by `Whisper::align`, mirroring the prompt
/// shape `generate` was given so word boundaries land where they were
/// scored. `*.en` checkpoints get `[sot]`; multilingual gets
/// `[sot, lang, transcribe]` for the batch's (already-validated uniform)
/// language token.
///
/// `<|notimestamps|>` must NOT be included: CTranslate2's
/// `WhisperReplica::align` appends it internally (`whisper.cc`), so an
/// explicit one would reach the decoder doubled, perturbing the
/// cross-attention the word timings derive from. faster-whisper passes
/// its `sot_sequence` without the token for the same reason.
fn build_align_start_sequence(
    tokenizer: &Tokenizer,
    specials: &SpecialTokens,
    multilingual: bool,
    language_token: &str,
) -> Result<Vec<usize>> {
    if !multilingual {
        return Ok(vec![specials.sot as usize]);
    }
    let lang_id = token_id(tokenizer, language_token)?;
    Ok(vec![
        specials.sot as usize,
        lang_id as usize,
        specials.transcribe as usize,
    ])
}

/// Guards against the silent-mismatch case where a caller pins
/// `:language` to a non-English code on an English-only checkpoint
/// (`*.en`). Decoding ignores the pinned token (the SOT block on `*.en`
/// is just `[<|startoftranscript|>]`) and runs English, but the
/// returned `language` would still echo the pinned code — misrouting
/// any downstream language-based logic.
fn reject_non_english_on_en_checkpoint(multilingual: bool, lang: &str) -> Result<()> {
    if !multilingual && lang != "en" {
        return Err(invalid_request(format!(
            "language {lang:?} requested on an English-only checkpoint; \
             only \"en\" is valid (or omit :language). Use a multilingual \
             checkpoint to transcribe other languages."
        )));
    }
    Ok(())
}

/// Pure check used by the `word_timestamps` path: returns the common
/// language token of the batch, or an `invalid_request` error if the
/// languages disagree. Extracted so the mixed-language guard can be
/// unit-tested without a loaded tokenizer.
fn uniform_align_language(per_audio_languages: &[String]) -> Result<&str> {
    let first = per_audio_languages
        .first()
        .ok_or_else(|| runtime_error("align: no audios in batch"))?;
    if per_audio_languages.iter().any(|l| l != first) {
        return Err(invalid_request(format!(
            "word_timestamps requires every audio in a batch to share the same \
             resolved language; got {per_audio_languages:?}. Pin :language or \
             split the batch."
        )));
    }
    Ok(first.as_str())
}

/// Builds the chunk-offset prefix-sum used to translate
/// `(audio_idx, within_audio_idx)` into a flat batch index. Result has
/// length `chunk_counts.len() + 1`, with `offsets[i]..offsets[i+1]` covering
/// audio `i`. Pulled out of `transcribe_many` so the index arithmetic can
/// be exercised in isolation.
fn compute_chunk_offsets(chunk_counts: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(chunk_counts.len() + 1);
    offsets.push(0);
    for n in chunk_counts {
        let prev = *offsets.last().expect("seeded above");
        offsets.push(prev + n);
    }
    offsets
}

/// Number of valid frames in chunk `chunk_idx` of a `samples_len`-sample
/// audio, in the units `sys::Whisper::align` expects.
///
/// Despite the API doc saying "encoder frames", faster-whisper passes the
/// mel-frame count (`samples / hop_length`, ~100 Hz) and that is what
/// produces correct DTW output — passing the encoder-frame count
/// (`mel / 2`, ~50 Hz) compresses every word into the first half of the
/// clip. We follow faster-whisper.
fn encoder_frames_for_chunk(
    samples_len: usize,
    chunk_idx: usize,
    preprocessor: &Preprocessor,
) -> usize {
    let start = chunk_idx * preprocessor.n_samples;
    let remaining = samples_len.saturating_sub(start);
    let chunk_samples = remaining.min(preprocessor.n_samples);
    (chunk_samples / preprocessor.hop_length)
        .min(preprocessor.nb_max_frames)
        .max(1)
}

/// Wall-clock seconds of real audio inside chunk `chunk_idx` of a
/// `samples_len`-sample audio — as opposed to the padded 30 s window.
/// `split_sub_segments` bounds every timestamp and fallback segment end by
/// it, so the tail chunk of a 35 s audio ends at 35 s, not 60 s
/// (faster-whisper bounds the fallback by `content_frames - seek`).
fn chunk_content_duration_s(
    samples_len: usize,
    chunk_idx: usize,
    preprocessor: &Preprocessor,
) -> f32 {
    let start = chunk_idx * preprocessor.n_samples;
    let remaining = samples_len.saturating_sub(start);
    remaining.min(preprocessor.n_samples) as f32 / preprocessor.sampling_rate as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::kind_from_chain;
    use ndarray::Array2;

    fn tiny_preprocessor() -> Preprocessor {
        Preprocessor {
            feature_size: 80,
            hop_length: 160,
            n_fft: 400,
            n_samples: 480_000,
            nb_max_frames: 3_000,
            sampling_rate: 16_000,
            mel_filters: Array2::<f64>::zeros((80, 201)),
        }
    }

    #[test]
    fn compute_chunk_offsets_is_a_prefix_sum() {
        assert_eq!(compute_chunk_offsets(&[]), vec![0]);
        assert_eq!(compute_chunk_offsets(&[3]), vec![0, 3]);
        // Three audios, each 2 / 5 / 1 chunks — offsets must let us
        // recover any (audio_idx, within_audio_idx) -> global_idx with
        // `offsets[audio_idx] + within_audio_idx`.
        let offsets = compute_chunk_offsets(&[2, 5, 1]);
        assert_eq!(offsets, vec![0, 2, 7, 8]);

        let ranges: Vec<_> = (0..3).map(|i| offsets[i]..offsets[i + 1]).collect();
        assert_eq!(ranges[0].clone().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(ranges[1].clone().collect::<Vec<_>>(), vec![2, 3, 4, 5, 6]);
        assert_eq!(ranges[2].clone().collect::<Vec<_>>(), vec![7]);
    }

    #[test]
    fn validate_feature_budget_pins_the_cap_boundary() {
        let preprocessor = tiny_preprocessor();
        let chunk_elems = 80 * 3_000;

        // Five minutes of 16 kHz audio is 10 chunks, under the cap, and the
        // projected element count must match the flat buffer exactly.
        assert_eq!(
            validate_feature_budget(&preprocessor, [16_000 * 300]).unwrap(),
            10 * chunk_elems
        );

        // The exact chunk cap passes and one chunk past fails from sample
        // counts alone across full 30 s clips, 1-sample clips (each padded to
        // a full window), and a single long audio.
        for (ok_lengths, over_lengths) in [
            (
                vec![480_000_usize; MAX_ENCODER_CHUNKS],
                vec![480_000_usize; MAX_ENCODER_CHUNKS + 1],
            ),
            (
                vec![1_usize; MAX_ENCODER_CHUNKS],
                vec![1_usize; MAX_ENCODER_CHUNKS + 1],
            ),
            (
                vec![480_000 * MAX_ENCODER_CHUNKS],
                vec![480_000 * MAX_ENCODER_CHUNKS + 1],
            ),
        ] {
            assert_eq!(
                validate_feature_budget(&preprocessor, ok_lengths).unwrap(),
                MAX_ENCODER_CHUNKS * chunk_elems
            );
            let err = validate_feature_budget(&preprocessor, over_lengths).unwrap_err();
            assert_eq!(kind_from_chain(&err), Some("invalid_request"));
            assert!(format!("{err:#}").contains("exceeds"));
        }

        // Summing chunk counts rejects usize overflow instead of wrapping.
        let one_sample_window = Preprocessor {
            n_samples: 1,
            ..tiny_preprocessor()
        };
        let err = validate_feature_budget(&one_sample_window, [usize::MAX, 1]).unwrap_err();
        assert_eq!(kind_from_chain(&err), Some("invalid_request"));
        assert!(format!("{err:#}").contains("overflows"));

        // The mel-buffer byte cap still rejects oversized custom preprocessor
        // shapes within `MAX_ENCODER_CHUNKS`.
        let wide = Preprocessor {
            feature_size: 200_000,
            ..tiny_preprocessor()
        };
        let err = validate_feature_budget(&wide, [480_000]).unwrap_err();
        assert_eq!(kind_from_chain(&err), Some("invalid_request"));
        assert!(format!("{err:#}").contains("bytes exceeds"));
    }

    #[test]
    fn chunk_content_duration_uses_real_audio_length() {
        let preprocessor = tiny_preprocessor();

        // Full first chunk of a 35 s audio covers the whole 30 s window.
        let full = chunk_content_duration_s(560_000, 0, &preprocessor);
        assert!((full - 30.0).abs() < 1e-6, "got {full}");

        // The tail chunk holds 5 s of real audio — fallback segment ends
        // must land at 35 s absolute, not 60 s.
        let tail = chunk_content_duration_s(560_000, 1, &preprocessor);
        assert!((tail - 5.0).abs() < 1e-6, "got {tail}");

        // A 3 s clip's only chunk ends at 3 s, not the padded 30 s.
        let short = chunk_content_duration_s(48_000, 0, &preprocessor);
        assert!((short - 3.0).abs() < 1e-6, "got {short}");
    }

    #[test]
    fn encoder_frames_for_chunk_clamps_to_nb_max_frames() {
        let preprocessor = tiny_preprocessor();

        // Full 30 s chunk: samples / hop = 480_000 / 160 = 3000 frames,
        // matches `nb_max_frames` exactly. Clamp is a no-op.
        assert_eq!(encoder_frames_for_chunk(480_000, 0, &preprocessor), 3000);

        // Partial first chunk: half-second of audio = 8000 samples →
        // 8000 / 160 = 50 frames.
        assert_eq!(encoder_frames_for_chunk(8_000, 0, &preprocessor), 50);

        // Second chunk of 35 s audio: only 5 s remain → 80_000 / 160 = 500.
        assert_eq!(encoder_frames_for_chunk(560_000, 1, &preprocessor), 500);

        // Tail past the end must clamp to a non-zero minimum so `align`
        // never sees `num_frames = 0` (which the DTW path would divide by).
        assert_eq!(encoder_frames_for_chunk(480_000, 5, &preprocessor), 1);
    }

    #[test]
    fn avg_logprob_undoes_the_length_penalty_like_faster_whisper() {
        // Cumulative log probability -60 over 100 generated tokens: the
        // CTranslate2 score is -60 / 100^penalty, faster-whisper reports
        // -60 / 101 for every penalty.
        for penalty in [0.0_f32, 1.0, 2.0, -0.5] {
            let score = -60.0 / 100_f32.powf(penalty);
            let got = avg_logprob(score, 100, penalty);
            assert!(
                (got - -60.0 / 101.0).abs() < 1e-5,
                "penalty {penalty}: {got}"
            );
        }
    }

    #[test]
    fn avg_logprob_undoes_a_length_penalty_whose_power_overflows_f32() {
        // 100^20 overflows f32 but not f64. The CTranslate2 score
        // -60 / 100^20 is still a (subnormal) f32.
        let score = (-60.0 / 100_f64.powi(20)) as f32;
        let got = avg_logprob(score, 100, 20.0);
        assert!((got - -60.0 / 101.0).abs() < 1e-4, "{got}");
    }

    #[test]
    fn finite_rejects_the_avg_logprob_of_an_overflowing_length_penalty() {
        // CTranslate2's f32 math turns cum_logprob / 100^1e30 into -0.0
        // and cum_logprob / 100^-1e30 into -inf; undoing either penalty
        // gives NaN or -inf, which Rustler cannot encode.
        for (score, penalty) in [(-0.0_f32, 1.0e30_f32), (f32::NEG_INFINITY, -1.0e30)] {
            let err = finite("avg_logprob", avg_logprob(score, 100, penalty)).unwrap_err();
            assert!(
                err.to_string().starts_with("avg_logprob is not finite"),
                "{err}"
            );
            assert_eq!(crate::errors::kind_from_chain(&err), None);
        }
    }

    #[test]
    fn uniform_align_language_passes_through_matching_batch() {
        let langs = vec!["<|en|>".to_owned(), "<|en|>".to_owned()];
        assert_eq!(uniform_align_language(&langs).unwrap(), "<|en|>");
    }

    #[test]
    fn uniform_align_language_rejects_mixed_languages_as_invalid_request() {
        // Mixed-language batch + word_timestamps is a caller bug, not an
        // inference failure. The error category must reflect that so
        // Elixir surfaces `:invalid_request`.
        let langs = vec!["<|en|>".to_owned(), "<|de|>".to_owned()];
        let err = uniform_align_language(&langs).unwrap_err();
        assert_eq!(kind_from_chain(&err), Some("invalid_request"));
        let msg = format!("{err:#}");
        assert!(msg.contains("word_timestamps"), "got: {msg}");
        assert!(
            msg.contains("<|en|>") && msg.contains("<|de|>"),
            "got: {msg}"
        );
    }

    #[test]
    fn reject_non_english_on_en_checkpoint_allows_en() {
        assert!(reject_non_english_on_en_checkpoint(false, "en").is_ok());
    }

    #[test]
    fn reject_non_english_on_en_checkpoint_allows_anything_on_multilingual() {
        // Multilingual checkpoints decode the pinned language for real, so
        // the guard must not fire there.
        assert!(reject_non_english_on_en_checkpoint(true, "de").is_ok());
        assert!(reject_non_english_on_en_checkpoint(true, "fr").is_ok());
    }

    #[test]
    fn reject_non_english_on_en_checkpoint_rejects_non_en_as_invalid_request() {
        // Pinning :language to anything but "en" on an `.en` checkpoint
        // would otherwise be silently ignored by the prompt and then echoed
        // back in TranscriptionResult.language, misrouting downstream
        // language-based logic.
        let err = reject_non_english_on_en_checkpoint(false, "de").unwrap_err();
        assert_eq!(kind_from_chain(&err), Some("invalid_request"));
        let msg = format!("{err:#}");
        assert!(msg.contains("English-only"), "got: {msg}");
        assert!(msg.contains("\"de\""), "got: {msg}");
    }

    #[test]
    fn uniform_align_language_empty_batch_is_runtime_error() {
        // Reaching this guard with an empty per_audio_languages indicates
        // a NIF-internal bug (transcribe_many should already have early-
        // returned), so the category is runtime rather than invalid.
        let langs: Vec<String> = Vec::new();
        let err = uniform_align_language(&langs).unwrap_err();
        assert_eq!(kind_from_chain(&err), Some("runtime_error"));
    }
}
