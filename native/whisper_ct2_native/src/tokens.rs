#![allow(clippy::cast_precision_loss)]

use anyhow::{Result, anyhow};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// IDs of every Whisper special token we need to interpret the generated
/// sequence. Resolved once at model load by querying the HF tokenizer.
pub(crate) struct SpecialTokens {
    /// `<|startoftranscript|>`
    pub(crate) sot: u32,
    /// `<|transcribe|>`
    pub(crate) transcribe: u32,
    /// `<|0.00|>` — base of the 1501 timestamp-token range. Any token ID
    /// `>= timestamp_begin` is a timestamp; its value is
    /// `(id - timestamp_begin) * 0.02` seconds.
    pub(crate) timestamp_begin: u32,
}

impl SpecialTokens {
    pub(crate) fn resolve(inner: &Tokenizer) -> Result<Self> {
        // Whisper's timestamp tokens (`<|0.00|>` ..= `<|30.00|>`) are NOT
        // in the tokenizer vocab; they live in the model output space
        // immediately after `<|notimestamps|>`, matching faster-whisper's
        // convention: `timestamp_begin = no_timestamps_id + 1`. We
        // additionally probe `<|startofprev|>` without storing the ID:
        // `initial_prompt` pushes the literal string into the generate
        // prompt, and a tokenizer missing the token must fail loudly here
        // at load, not degrade at inference time.
        lookup(inner, STARTOFPREV)?;
        let no_timestamps = lookup(inner, NO_TIMESTAMPS)?;
        Ok(Self {
            sot: lookup(inner, SOT)?,
            transcribe: lookup(inner, TRANSCRIBE)?,
            timestamp_begin: no_timestamps + 1,
        })
    }
}

// Whisper special-token literals used in prompt construction. Centralised
// so the prompt builder and `SpecialTokens::resolve` cannot drift.
pub(crate) const SOT: &str = "<|startoftranscript|>";
pub(crate) const STARTOFPREV: &str = "<|startofprev|>";
pub(crate) const TRANSCRIBE: &str = "<|transcribe|>";
pub(crate) const NO_TIMESTAMPS: &str = "<|notimestamps|>";

fn lookup(inner: &Tokenizer, token: &str) -> Result<u32> {
    inner
        .token_to_id(token)
        .ok_or_else(|| anyhow!("special token {token} missing from tokenizer vocab"))
}

pub(crate) fn language_token(inner: &Tokenizer, code: &str) -> Result<String> {
    let token = format!("<|{code}|>");
    if inner.token_to_id(&token).is_none() {
        return Err(anyhow!("language token {token} not in vocab"));
    }
    Ok(token)
}

/// Decoder positions of every Whisper checkpoint (`max_target_positions`
/// in the Hugging Face config). faster-whisper uses the same constant as
/// its `max_length`.
const MAX_TARGET_POSITIONS: usize = 448;

pub(crate) fn token_id(inner: &Tokenizer, token: &str) -> Result<u32> {
    inner
        .token_to_id(token)
        .ok_or_else(|| anyhow!("token {token} missing from tokenizer vocab"))
}

pub(crate) fn encode_plain(tokenizer: &Tokenizer, text: &str) -> Result<Vec<String>> {
    let encodings = tokenizer
        .encode(text, &EncodeOptions::no_specials())
        .wait()
        .map_err(|e| anyhow!("failed to tokenize prompt text: {e}"))?;
    encodings
        .iter()
        .flat_map(|encoding| encoding.ids())
        .map(|&id| {
            tokenizer
                .id_to_token(id)
                .ok_or_else(|| anyhow!("token {id} missing from tokenizer vocab"))
        })
        .collect()
}

/// Builds the per-chunk prompt vector that `sys::Whisper::generate` consumes.
///
/// Layout:
///
/// ```text
/// [<|startofprev|> <initial_prompt_tokens>]? <|startoftranscript|> <|lang|>
///   <|transcribe|> [<|notimestamps|>]? <prefix_tokens>*
/// ```
///
/// `with_timestamps` controls whether `<|notimestamps|>` is appended; when
/// `false`, the model emits `<|t_..|>` tokens we parse back out.
///
/// Like faster-whisper's `get_prompt`, `build` keeps only the last
/// `max_length / 2 - 1` initial-prompt tokens and the first
/// `max_length / 2 - 1` prefix tokens, with `max_length` capped at the
/// decoder's [`MAX_TARGET_POSITIONS`]. CTranslate2 counts the prompt
/// against `max_length`, so a longer prompt shortens the output budget
/// until the transcript is cut off, empty, or an inference error.
pub(crate) struct PromptParts<'a> {
    pub(crate) sot: &'a str,
    pub(crate) startofprev: &'a str,
    pub(crate) language_token: &'a str,
    pub(crate) transcribe: &'a str,
    pub(crate) no_timestamps: &'a str,
    pub(crate) initial_prompt: &'a [String],
    pub(crate) prefix: &'a [String],
    pub(crate) with_timestamps: bool,
    /// `false` for English-only checkpoints (`*.en`): the SOT block is
    /// just `<|startoftranscript|>`. Multilingual checkpoints append the
    /// language and `<|transcribe|>` tokens, matching faster-whisper.
    pub(crate) multilingual: bool,
    /// The `max_length` passed to `generate`.
    pub(crate) max_length: usize,
}

impl PromptParts<'_> {
    pub(crate) fn build(&self) -> Vec<String> {
        let keep = (self.max_length.min(MAX_TARGET_POSITIONS) / 2).saturating_sub(1);
        let initial_prompt = &self.initial_prompt[self.initial_prompt.len().saturating_sub(keep)..];
        let prefix = &self.prefix[..self.prefix.len().min(keep)];
        let mut out: Vec<String> = Vec::with_capacity(initial_prompt.len() + prefix.len() + 5);
        if !initial_prompt.is_empty() {
            out.push(self.startofprev.to_owned());
            out.extend(initial_prompt.iter().cloned());
        }
        out.push(self.sot.to_owned());
        if self.multilingual {
            out.push(self.language_token.to_owned());
            out.push(self.transcribe.to_owned());
        }
        if !self.with_timestamps {
            out.push(self.no_timestamps.to_owned());
        }
        out.extend(prefix.iter().cloned());
        out
    }
}

/// One `<|start_ts|> text... <|end_ts|>` sub-segment carved out of a chunk's
/// generated token IDs. Offsets are relative to the chunk; the caller adds
/// the chunk's start time to produce absolute audio time.
#[derive(Debug)]
pub(crate) struct SubSegment {
    pub(crate) text_token_ids: Vec<u32>,
    pub(crate) start_in_chunk: f32,
    pub(crate) end_in_chunk: f32,
}

/// Parses a generated chunk's token IDs into `<|t_start|> text <|t_end|>`
/// sub-segments. Token IDs `>= timestamp_begin` are treated as timestamps.
///
/// Text with no opening timestamp is kept, never dropped — faster-whisper
/// keeps it too, and silent text loss is how multi-second turns turned
/// into empty transcripts. Such a run becomes its own sub-segment
/// spanning from the previous sub-segment's end (or 0) to the next
/// timestamp. The shapes that produce it:
///
/// - **No timestamps at all**: the prompt asked for `<|notimestamps|>`,
///   or the fine-tune ignored the timestamp instruction. The whole token
///   stream spans `[0, content_duration_s)`.
/// - **Text before the first timestamp**: a `:prefix` echo, or a
///   fine-tune opening with text. Spans `[0, first_timestamp]`.
/// - **Text between a closing and the next opening timestamp**:
///   alternating lone timestamps (`ts text ts text ts`) from fine-tunes
///   that never double the boundary token.
///
/// `content_duration_s` is the wall-clock length of the real audio inside
/// this chunk's window (≤ 30 s; the final chunk of an audio is usually
/// shorter — faster-whisper's `content_frames - seek` bound). It bounds
/// every timestamp, so a pair the model places in the silent padding
/// keeps its text as a zero-width sub-segment at the content end. It is
/// also the fallback `end_in_chunk` whenever no closing timestamp exists,
/// including the **unclosed pair** case: the model emitted
/// `<|t_start|> text [EOT]` with no closing timestamp. Some fine-tunes
/// (notably notebotIE Swiss-German) only reliably emit the opening
/// timestamp.
pub(crate) fn split_sub_segments(
    token_ids: &[u32],
    timestamp_begin: u32,
    content_duration_s: f32,
) -> Vec<SubSegment> {
    let mut out: Vec<SubSegment> = Vec::new();
    let mut i = 0;

    while i < token_ids.len() {
        let preamble_start = i;

        while i < token_ids.len() && token_ids[i] < timestamp_begin {
            i += 1;
        }

        if preamble_start < i {
            // Text with no opening timestamp: span it from the previous
            // sub-segment's end to the next timestamp (or the chunk's
            // real audio end), clamped so the segment cannot invert.
            let prev_end_s = out.last().map_or(0.0, |s| s.end_in_chunk);
            let end_in_chunk = if i < token_ids.len() {
                timestamp_seconds(token_ids[i], timestamp_begin).min(content_duration_s)
            } else {
                content_duration_s
            }
            .max(prev_end_s);
            out.push(SubSegment {
                text_token_ids: token_ids[preamble_start..i].to_vec(),
                start_in_chunk: prev_end_s,
                end_in_chunk,
            });
            if i >= token_ids.len() {
                break;
            }
        }

        let start_id = token_ids[i];
        let text_start = i + 1;
        i += 1;

        while i < token_ids.len() && token_ids[i] < timestamp_begin {
            i += 1;
        }

        if i >= token_ids.len() {
            // Unclosed pair: model emitted `<|t_start|> text [EOT]` with
            // no closing timestamp. Flush the pending text with the
            // chunk's real audio end as the fallback boundary instead of
            // silently dropping it. A start hallucinated into the silent
            // padding (past the real audio) is clamped to that same
            // boundary so the segment cannot invert.
            if text_start < token_ids.len() {
                out.push(SubSegment {
                    text_token_ids: token_ids[text_start..].to_vec(),
                    start_in_chunk: timestamp_seconds(start_id, timestamp_begin)
                        .min(content_duration_s),
                    end_in_chunk: content_duration_s,
                });
            }
            break;
        }

        let end_id = token_ids[i];
        let text_end = i;
        i += 1;

        if text_start >= text_end {
            continue;
        }

        out.push(SubSegment {
            text_token_ids: token_ids[text_start..text_end].to_vec(),
            start_in_chunk: timestamp_seconds(start_id, timestamp_begin).min(content_duration_s),
            end_in_chunk: timestamp_seconds(end_id, timestamp_begin).min(content_duration_s),
        });
    }
    out
}

#[inline]
fn timestamp_seconds(token_id: u32, timestamp_begin: u32) -> f32 {
    (token_id - timestamp_begin) as f32 * 0.02
}

/// Decodes a flat list of text-only token IDs to a single string.
pub(crate) fn decode_ids(tokenizer: &Tokenizer, ids: &[u32]) -> Result<String> {
    tokenizer
        .decode(ids, &DecodeOptions::default())
        .map_err(|e| anyhow!("failed to decode tokens: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEGIN: u32 = 50_000;
    const CHUNK_S: f32 = 30.0;

    fn ts(offset: u32) -> u32 {
        BEGIN + offset
    }

    #[test]
    fn split_sub_segments_returns_empty_for_no_tokens() {
        assert!(split_sub_segments(&[], BEGIN, CHUNK_S).is_empty());
    }

    #[test]
    fn split_sub_segments_keeps_preamble_before_first_timestamp() {
        // faster-whisper keeps text preceding the first timestamp (its
        // slices run from index 0); dropping it silently loses transcript
        // content on `:prefix` echoes and misbehaving fine-tunes. The
        // preamble becomes its own sub-segment spanning [0, first ts].
        let out = split_sub_segments(&[10, 20, ts(50), 100, 101, ts(100)], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text_token_ids, vec![10, 20]);
        assert!((out[0].start_in_chunk - 0.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - 1.0).abs() < 1e-6);
        assert_eq!(out[1].text_token_ids, vec![100, 101]);
        assert!((out[1].start_in_chunk - 1.0).abs() < 1e-6);
        assert!((out[1].end_in_chunk - 2.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_preamble_before_zero_timestamp_is_zero_width() {
        // A first timestamp of <|0.00|> leaves the preamble no time to
        // span — the text still survives as a zero-width sub-segment.
        let out = split_sub_segments(&[10, ts(0), 100, ts(100)], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text_token_ids, vec![10]);
        assert!((out[0].start_in_chunk - 0.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - 0.0).abs() < 1e-6);
        assert_eq!(out[1].text_token_ids, vec![100]);
    }

    #[test]
    fn split_sub_segments_keeps_text_between_lone_timestamps() {
        // Alternating lone timestamps (`ts text ts text ts`) from a
        // fine-tune that never doubles the boundary token: the text after
        // a closing timestamp used to be discarded as preamble. It must
        // survive, spanning the gap between the surrounding timestamps.
        let out = split_sub_segments(&[ts(0), 100, ts(50), 200, ts(150)], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text_token_ids, vec![100]);
        assert!((out[0].start_in_chunk - 0.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - 1.0).abs() < 1e-6);
        assert_eq!(out[1].text_token_ids, vec![200]);
        assert!((out[1].start_in_chunk - 1.0).abs() < 1e-6);
        assert!((out[1].end_in_chunk - 3.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_keeps_trailing_text_after_lone_closing_timestamp() {
        // `ts text ts text [EOT]`: the tail text has neither an opening
        // nor a closing timestamp and falls back to the chunk's real
        // audio end.
        let out = split_sub_segments(&[ts(0), 100, ts(50), 200], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text_token_ids, vec![100]);
        assert_eq!(out[1].text_token_ids, vec![200]);
        assert!((out[1].start_in_chunk - 1.0).abs() < 1e-6);
        assert!((out[1].end_in_chunk - CHUNK_S).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_handles_back_to_back_pairs() {
        let out = split_sub_segments(&[ts(0), 100, ts(50), ts(50), 200, ts(150)], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text_token_ids, vec![100]);
        assert!((out[0].end_in_chunk - 1.0).abs() < 1e-6);
        assert_eq!(out[1].text_token_ids, vec![200]);
        assert!((out[1].start_in_chunk - 1.0).abs() < 1e-6);
        assert!((out[1].end_in_chunk - 3.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_skips_pairs_with_empty_text() {
        let out = split_sub_segments(&[ts(0), ts(50)], BEGIN, CHUNK_S);
        assert!(out.is_empty());
    }

    #[test]
    fn split_sub_segments_flushes_all_text_when_no_timestamps_emitted() {
        // `<|notimestamps|>` mode or fine-tunes that just refuse to emit
        // timestamps: the whole token stream becomes one segment spanning
        // [0, content_duration_s).
        let out = split_sub_segments(&[100, 101, 102, 103], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text_token_ids, vec![100, 101, 102, 103]);
        assert!((out[0].start_in_chunk - 0.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - CHUNK_S).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_flushes_text_after_unclosed_start_timestamp() {
        // Some fine-tunes emit `<|t_start|> text [EOT]` without a closing
        // timestamp. The text must be flushed with `content_duration_s` as
        // the fallback end, not dropped.
        let out = split_sub_segments(&[ts(0), 100, 101, 102], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text_token_ids, vec![100, 101, 102]);
        assert!((out[0].start_in_chunk - 0.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - CHUNK_S).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_flushes_trailing_text_after_closed_pair() {
        // Mixed case: one balanced pair followed by an unclosed
        // `<|t_start|> text` tail. Both must appear in the output.
        let out = split_sub_segments(&[ts(0), 100, ts(50), ts(60), 200, 201], BEGIN, CHUNK_S);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text_token_ids, vec![100]);
        assert_eq!(out[1].text_token_ids, vec![200, 201]);
        assert!((out[1].start_in_chunk - 1.2).abs() < 1e-6);
        assert!((out[1].end_in_chunk - CHUNK_S).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_fallback_ends_at_content_duration() {
        // The tail chunk of a 35 s audio holds 5 s of real audio; an
        // unclosed pair must end there, not at the padded 30 s window.
        let out = split_sub_segments(&[ts(0), 100], BEGIN, 5.0);
        assert_eq!(out.len(), 1);
        assert!((out[0].end_in_chunk - 5.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_clamps_unclosed_start_past_content_end() {
        // A start timestamp hallucinated into the silent padding (10 s
        // on a 5 s tail) must not yield an inverted segment: the start
        // is clamped to the content end alongside the fallback end.
        let out = split_sub_segments(&[ts(500), 100], BEGIN, 5.0);
        assert_eq!(out.len(), 1);
        assert!((out[0].start_in_chunk - 5.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - 5.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_clamps_closed_pair_past_content_end() {
        // A closed pair hallucinated into the silent padding (10 s to
        // 11 s on a 5 s tail) keeps its text at the content end.
        let out = split_sub_segments(&[ts(500), 100, ts(550)], BEGIN, 5.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text_token_ids, vec![100]);
        assert!((out[0].start_in_chunk - 5.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - 5.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_clamps_closed_pair_end_straddling_content_end() {
        let out = split_sub_segments(&[ts(0), 100, ts(400)], BEGIN, 5.0);
        assert_eq!(out.len(), 1);
        assert!((out[0].start_in_chunk - 0.0).abs() < 1e-6);
        assert!((out[0].end_in_chunk - 5.0).abs() < 1e-6);
    }

    #[test]
    fn split_sub_segments_drops_lone_dangling_start_timestamp() {
        // `<|t_start|>` immediately followed by EOT (no text) still
        // produces nothing — there is nothing to flush.
        let out = split_sub_segments(&[ts(0)], BEGIN, CHUNK_S);
        assert!(out.is_empty());
    }

    #[test]
    fn timestamp_seconds_uses_two_centisecond_step() {
        assert!((timestamp_seconds(BEGIN, BEGIN) - 0.0).abs() < 1e-6);
        assert!((timestamp_seconds(BEGIN + 1, BEGIN) - 0.02).abs() < 1e-6);
        assert!((timestamp_seconds(BEGIN + 1500, BEGIN) - 30.0).abs() < 1e-4);
    }

    // PromptParts uses the literal token strings from this module, not
    // numeric ids, so we can build prompts without a loaded tokenizer.
    fn parts<'a>(
        initial_prompt: &'a [String],
        prefix: &'a [String],
        with_timestamps: bool,
        multilingual: bool,
        lang: &'a str,
    ) -> PromptParts<'a> {
        PromptParts {
            sot: SOT,
            startofprev: STARTOFPREV,
            language_token: lang,
            transcribe: TRANSCRIBE,
            no_timestamps: NO_TIMESTAMPS,
            initial_prompt,
            prefix,
            with_timestamps,
            multilingual,
            max_length: 448,
        }
    }

    fn numbered(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("t{i}")).collect()
    }

    #[test]
    fn prompt_english_only_no_timestamps() {
        // .en checkpoints: SOT block is just `<|startoftranscript|>`,
        // then `<|notimestamps|>`. No lang or `<|transcribe|>`.
        let p = parts(&[], &[], false, false, "<|en|>");
        assert_eq!(p.build(), vec![SOT.to_owned(), NO_TIMESTAMPS.to_owned()]);
    }

    #[test]
    fn prompt_multilingual_with_timestamps() {
        // Multilingual + with_timestamps: SOT, lang, transcribe, no
        // `<|notimestamps|>` because the model must emit timestamps.
        let p = parts(&[], &[], true, true, "<|de|>");
        assert_eq!(
            p.build(),
            vec![SOT.to_owned(), "<|de|>".to_owned(), TRANSCRIBE.to_owned()]
        );
    }

    #[test]
    fn prompt_with_initial_prompt_prepends_startofprev() {
        let initial = vec!["hello".to_owned(), "world".to_owned()];
        let p = parts(&initial, &[], false, true, "<|en|>");
        assert_eq!(
            p.build(),
            vec![
                STARTOFPREV.to_owned(),
                "hello".to_owned(),
                "world".to_owned(),
                SOT.to_owned(),
                "<|en|>".to_owned(),
                TRANSCRIBE.to_owned(),
                NO_TIMESTAMPS.to_owned(),
            ]
        );
    }

    #[test]
    fn prompt_with_prefix_appended_after_sot_block() {
        let prefix = vec!["The".to_owned(), "topic".to_owned()];
        let p = parts(&[], &prefix, false, true, "<|en|>");
        assert_eq!(
            p.build(),
            vec![
                SOT.to_owned(),
                "<|en|>".to_owned(),
                TRANSCRIBE.to_owned(),
                NO_TIMESTAMPS.to_owned(),
                "The".to_owned(),
                "topic".to_owned(),
            ]
        );
    }

    #[test]
    fn prompt_keeps_last_223_initial_prompt_tokens_at_max_length_448() {
        // faster-whisper keeps `previous_tokens[-(max_length // 2 - 1):]`:
        // the context closest to the audio survives.
        let initial = numbered(600);
        let p = parts(&initial, &[], true, true, "<|en|>");
        let mut expected = vec![STARTOFPREV.to_owned()];
        expected.extend_from_slice(&initial[377..]);
        expected.extend([SOT.to_owned(), "<|en|>".to_owned(), TRANSCRIBE.to_owned()]);
        assert_eq!(p.build(), expected);
    }

    #[test]
    fn prompt_keeps_first_223_prefix_tokens_at_max_length_448() {
        // faster-whisper keeps `prefix_tokens[: max_length // 2 - 1]`.
        let prefix = numbered(600);
        let p = parts(&[], &prefix, true, true, "<|en|>");
        let mut expected = vec![SOT.to_owned(), "<|en|>".to_owned(), TRANSCRIBE.to_owned()];
        expected.extend_from_slice(&prefix[..223]);
        assert_eq!(p.build(), expected);
    }

    #[test]
    fn prompt_keeps_last_223_initial_prompt_tokens_when_max_length_exceeds_448() {
        // The decoder has 448 positions, so a larger `max_length` must not
        // let a longer prompt through.
        let initial = numbered(600);
        let p = PromptParts {
            max_length: 1000,
            ..parts(&initial, &[], true, true, "<|en|>")
        };
        let mut expected = vec![STARTOFPREV.to_owned()];
        expected.extend_from_slice(&initial[377..]);
        expected.extend([SOT.to_owned(), "<|en|>".to_owned(), TRANSCRIBE.to_owned()]);
        assert_eq!(p.build(), expected);
    }

    #[test]
    fn prompt_drops_startofprev_when_max_length_leaves_no_prompt_budget() {
        let initial = numbered(3);
        let p = PromptParts {
            max_length: 2,
            ..parts(&initial, &[], true, true, "<|en|>")
        };
        assert_eq!(
            p.build(),
            vec![SOT.to_owned(), "<|en|>".to_owned(), TRANSCRIBE.to_owned()]
        );
    }
}
