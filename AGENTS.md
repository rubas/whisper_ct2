# whisper_ct2

Elixir bindings for Whisper speech-to-text through CTranslate2: a Rustler NIF
over the `ct2rs-sys` crate, with no Python at runtime. `README.md` describes
the public API. This file holds the rules for work in the repo.

## Builds and tests

- `config/config.exs` builds the NIF from source in this repo, unless
  `WHISPER_CT2_BUILD=0` is set, which only the Hex publish job does. The
  first compile builds CTranslate2 and takes about 10 minutes. Later compiles
  reuse the Cargo target directory.
- `task test:integration` downloads the tiny.en and tiny models and the JFK
  clip (about 150 MB) and runs real transcriptions. CI runs it weekly and on
  manual dispatch, never on a pull request. Run it locally after you change
  the NIF.
- `tools/*/generate.py` write the golden fixtures from `faster-whisper`. Run
  them only when the reference implementation changes.
- `test/fixtures/` is gitignored and downloaded on demand, except the
  `*_golden/` directories. Git tracks those, so the parity tests run without
  network access.

## Release

[docs/release.md](docs/release.md) is the runbook. Git tracks
`checksum-Elixir.WhisperCt2.Native.exs`, so the checksum of each tagged
release stays in the repo.

- A merge to `main` that bumps `@version` in `mix.exs` tags the version and
  builds the release assets. Bump it only in a release PR.
- A merge to `main` that changes `checksum-Elixir.WhisperCt2.Native.exs`
  publishes the version to Hex, and Hex versions are immutable. Change that
  file only in the checksum PR of a release, which `task checksum:download`
  writes.

## Design decisions

- The NIF calls `ct2rs_sys::Whisper` directly and owns the mel filterbank,
  the prompt, and the word alignment. The high-level `ct2rs::Whisper` wrapper
  takes no `initial_prompt` or `prefix` and no batch of several audios.
- `transcribe_batch/3` runs the chunks of all audios in windows of 16. The
  encoder runs once per window, and language detection, decoding and alignment
  share that output. A larger window needs hundreds of gigabytes on long audio.
- English-only checkpoints (`*.en`) get only `<|startoftranscript|>` as the
  start of the prompt. Multilingual checkpoints also get the language token
  and `<|transcribe|>`. `PromptParts::build` in `tokens.rs` holds this branch.
  Keep it.
- The tokenizer vocabulary has no timestamp tokens. Their base ID is
  `no_timestamps_id + 1`, as in faster-whisper. See
  `SpecialTokens::resolve` in `tokens.rs`.
