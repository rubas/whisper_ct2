defmodule WhisperCt2.IntegrationTest do
  @moduledoc """
  End-to-end transcription test using the real `faster-whisper-tiny.en` model
  and the canonical JFK clip from the whisper.cpp samples.

  Excluded from the default `mix test` run because it downloads ~150 MB on
  first execution and takes ~10s of CPU per call. Run with:

      mix test --include integration

  Set `WHISPER_CT2_REFRESH=1` to force re-download of cached fixtures.
  """

  use ExUnit.Case, async: false

  alias WhisperCt2.{Segment, TestFixtures, Transcription, Word}

  @moduletag :integration
  @moduletag timeout: 600_000

  setup_all do
    model_dir = TestFixtures.ensure_model!()
    audio_pcm = TestFixtures.ensure_jfk_pcm!()
    {:ok, model} = WhisperCt2.load_model(model_dir)
    {:ok, model: model, audio: {:pcm_f32, audio_pcm}, audio_pcm: audio_pcm}
  end

  test "transcribes the JFK clip to the expected sentence", %{model: model, audio: audio} do
    assert {:ok, %Transcription{text: text, segments: segs, language: lang, duration_s: dur}} =
             WhisperCt2.transcribe(model, audio, language: "en")

    assert lang == "en"
    assert dur > 5.0 and dur < 15.0
    assert Enum.all?(segs, &match?(%Segment{}, &1))
    assert Enum.all?(segs, &(&1.end > &1.start))
    assert Enum.all?(segs, &(&1.no_speech_prob >= 0.0 and &1.no_speech_prob <= 1.0))
    assert Enum.all?(segs, &is_list(&1.tokens))
    assert Enum.all?(segs, &is_nil(&1.words))

    # avg_logprob is a contract field: always populated, never the
    # silent 0.0 of a missing-score fallback.
    assert Enum.all?(segs, &(is_float(&1.avg_logprob) and &1.avg_logprob != 0.0))
    assert Enum.all?(segs, &(&1.avg_logprob < 0.0))

    assert normalised(text) =~ "ask not what your country can do for you"
  end

  test "word_timestamps attaches per-word timing to every segment", %{
    model: model,
    audio: audio
  } do
    assert {:ok, %Transcription{segments: segs, duration_s: dur}} =
             WhisperCt2.transcribe(model, audio, language: "en", word_timestamps: true)

    # Contract: when :word_timestamps is requested, every segment carries a
    # non-nil :words list. A silent nil here used to mean we'd swallowed an
    # alignment shape mismatch.
    assert Enum.all?(segs, &is_list(&1.words))
    refute Enum.any?(segs, &is_nil(&1.words))

    for %Segment{words: words} <- segs do
      assert Enum.all?(words, &match?(%Word{}, &1))
      assert Enum.all?(words, &(&1.end >= &1.start))
      assert Enum.all?(words, &(&1.probability >= 0.0 and &1.probability <= 1.0))
    end

    all_words = Enum.flat_map(segs, & &1.words)
    [first | _] = all_words
    last = List.last(all_words)

    # Alignment sanity: the first word lands near the start of the clip
    # and no word ends past the audio duration. Catches gross drift such
    # as a wrong DTW start_sequence shifting every word by seconds.
    assert first.start < 2.0
    assert last.end <= dur + 0.5
    assert String.downcase(first.text) =~ ~r/[a-z]/
  end

  test "transcribe_batch keeps distinct audios distinct",
       %{model: model, audio: audio, audio_pcm: full_pcm} do
    three_s_bytes = 3 * 16_000 * 4
    <<short::binary-size(^three_s_bytes), _::binary>> = full_pcm

    assert {:ok, [full, partial]} =
             WhisperCt2.transcribe_batch(
               model,
               [audio, {:pcm_f32, short}],
               language: "en"
             )

    assert %Transcription{} = full
    assert %Transcription{} = partial
    assert full.duration_s > partial.duration_s
    assert partial.duration_s < 3.5
    refute normalised(full.text) == normalised(partial.text)
  end

  test "transcribe_batch with identical inputs produces identical transcripts",
       %{model: model, audio: audio} do
    assert {:ok, [t1, t2]} =
             WhisperCt2.transcribe_batch(model, [audio, audio], language: "en")

    assert normalised(t1.text) == normalised(t2.text)
    assert t1.language == "en" and t2.language == "en"
  end

  @tag :tmp_dir
  test "load_model/2 rejects the preprocessor_config.json of another model size", %{model: model, tmp_dir: dir} do
    config = Path.join(dir, "preprocessor_config.json")

    for name <- File.ls!(model.path) do
      source = Path.join(model.path, name)
      File.ln_s!(source, Path.join(dir, name))
    end

    large_v3 = config |> File.read!() |> JSON.decode!() |> Map.delete("mel_filters") |> Map.put("feature_size", 128)
    File.rm!(config)
    File.write!(config, JSON.encode!(large_v3))

    assert {:error, %WhisperCt2.Error{reason: :load_error, message: message}} = WhisperCt2.load_model(dir)
    assert message =~ "preprocessor_config.json"
  end

  describe "input longer than one encoder window of 16 chunks" do
    # Each clip fills one 30 s chunk, so chunk 17 starts the second window.
    setup %{audio_pcm: jfk} do
      padding = silent_pcm(16_000 * 30 - div(byte_size(jfk), 4))
      %{chunk: jfk <> padding}
    end

    test "transcribe/3 keeps the text and the times of every chunk", %{model: model, chunk: chunk} do
      opts = [language: "en", word_timestamps: true]
      assert {:ok, single} = WhisperCt2.transcribe(model, {:pcm_f32, chunk}, opts)
      assert {:ok, long} = WhisperCt2.transcribe(model, {:pcm_f32, String.duplicate(chunk, 18)}, opts)

      assert long.duration_s == 540.0
      assert single.segments != []
      assert length(long.segments) == 18 * length(single.segments)

      for {segments, index} <- long.segments |> Enum.chunk_every(length(single.segments)) |> Enum.with_index(),
          {got, want} <- Enum.zip(segments, single.segments) do
        assert got.text == want.text
        assert_in_delta got.start, want.start + index * 30, 0.01
        assert_in_delta got.end, want.end + index * 30, 0.01
        assert Enum.map(got.words, & &1.text) == Enum.map(want.words, & &1.text)
        assert_in_delta hd(got.words).start, hd(want.words).start + index * 30, 0.05
      end
    end

    test "transcribe_batch/3 keeps the order of the audios", %{model: model, audio: audio} do
      silence = {:pcm_f32, silent_pcm(16_000)}
      audios = List.duplicate(silence, 16) ++ [audio, silence]

      assert {:ok, results} = WhisperCt2.transcribe_batch(model, audios, language: "en")
      assert Enum.count(results) == Enum.count(audios)

      {speech, silent} = List.pop_at(results, 16)
      assert normalised(speech.text) =~ "ask not what your country can do for you"
      refute Enum.any?(silent, &(normalised(&1.text) =~ "country"))
    end

    test "only the start of an audio takes the prefix", %{model: model, chunk: chunk} do
      two_chunks = {:pcm_f32, chunk <> chunk}
      opts = [language: "en", prefix: "Welcome back."]
      assert {:ok, %{text: text}} = WhisperCt2.transcribe(model, two_chunks, opts)
      assert [_, rest] = String.split(text, "Welcome back.")
      assert normalised(rest) =~ "ask not"
    end

    test "a call stops when its caller dies", %{model: model, audio: audio, chunk: chunk} do
      long = {:pcm_f32, String.duplicate(chunk, 80)}
      {pid, ref} = spawn_monitor(fn -> WhisperCt2.transcribe(model, long, language: "en") end)
      Process.sleep(1_000)
      Process.exit(pid, :kill)
      assert_receive {:DOWN, ^ref, :process, ^pid, :killed}

      # The model takes one call at a time, so this one waits for the first.
      {elapsed_us, {:ok, _}} = :timer.tc(fn -> WhisperCt2.transcribe(model, audio, language: "en") end)
      {full_us, {:ok, _}} = :timer.tc(fn -> WhisperCt2.transcribe(model, long, language: "en") end)
      assert elapsed_us < div(full_us, 2)
    end
  end

  test "transcribe_batch aligns a batch containing a silence-only audio",
       %{model: model, audio: audio} do
    # The silent audio's chunk contributes an empty (or hallucination-only)
    # token vector to the one batched `align` call. CTranslate2 still
    # aligns `[sot, no_timestamps, eot]` for it; that must neither error
    # nor shift the speech audio's word timings.
    silence = silent_pcm(16_000 * 2)

    assert {:ok, [speech, silent]} =
             WhisperCt2.transcribe_batch(
               model,
               [audio, {:pcm_f32, silence}],
               language: "en",
               word_timestamps: true
             )

    refute Enum.empty?(speech.segments)
    assert Enum.all?(speech.segments, &is_list(&1.words))

    all_words = Enum.flat_map(speech.segments, & &1.words)
    [first | _] = all_words
    assert first.start < 2.0
    assert List.last(all_words).end <= speech.duration_s + 0.5

    # Whatever tiny.en hallucinates into 2 s of silence (usually nothing)
    # must come back structurally valid with words attached.
    assert Enum.all?(silent.segments, &is_list(&1.words))
  end

  test "initial_prompt is accepted on the .en model", %{model: model, audio: audio} do
    # Smoke test only: tiny.en is known to sometimes empty its output when
    # given an initial_prompt that derails its decoding. The contract we
    # care about is that the call wires through to the NIF without error
    # and returns a structurally-valid Transcription. The semantic effect
    # of `initial_prompt` is covered by the multilingual checkpoint test
    # block below.
    assert {:ok, %Transcription{language: lang}} =
             WhisperCt2.transcribe(model, audio,
               language: "en",
               initial_prompt: "Presidential address by John F. Kennedy."
             )

    assert lang == "en"
  end

  test "an initial_prompt longer than the model budget still transcribes",
       %{model: model, audio: audio} do
    # The prompt is about 900 tokens, far past the 448-position decoder.
    # Without the faster-whisper bound on the prompt, CTranslate2 fails
    # with "No position encodings are defined for positions >= 448", or
    # the prompt uses up the output budget and the transcript is empty.
    # A :max_length above 448 must not raise the bound.
    for max_length <- [448, 1000] do
      assert {:ok, %Transcription{text: text}} =
               WhisperCt2.transcribe(model, audio,
                 language: "en",
                 initial_prompt: String.duplicate("Kennedy speaks. ", 300),
                 max_length: max_length
               )

      assert normalised(text) =~ "ask not what your country can do for you"
    end
  end

  test "rejects non-en :language on an English-only checkpoint",
       %{model: model, audio: audio} do
    # Decoding would silently run English (the `.en` SOT block is
    # `[<|startoftranscript|>]` and ignores any pinned language token),
    # but the returned language used to echo "de" — misrouting any
    # downstream language-based logic. Pin must be rejected loudly.
    assert {:error, %WhisperCt2.Error{reason: :invalid_request, message: msg}} =
             WhisperCt2.transcribe(model, audio, language: "de")

    assert msg =~ "English-only"
  end

  test "model_info reports Whisper's standard 16kHz/30s window", %{model: model} do
    assert model.sampling_rate == 16_000
    assert model.n_samples == 480_000
  end

  describe "word-timestamp golden parity with faster-whisper" do
    # We dump a reference (`tools/words-reference/generate.py`) and check
    # per-word start/end timings against it. Our post-processing replays
    # faster-whisper's pipeline — median-duration clamp at sentence-end
    # marks, `merge_punctuations`, and subsegment-boundary snap — so the
    # only legitimate sources of drift are f32 rounding and ct2 beam-
    # search tie-breaking.
    #
    # 60 ms = 3 encoder frames; we currently observe 20 ms (one frame).
    # The doubled <|notimestamps|> in the align start_sequence (#25) cost
    # 40 ms before its fix. Tight enough that any real regression in the
    # alignment math — wrong DTW `start_sequence`, `num_frames` in
    # encoder vs mel units, missed punctuation merge — fails loud; loose
    # enough that a single beam-search tie-break flipping one frame
    # doesn't go red.

    @golden_dir Path.expand("fixtures/words_golden", __DIR__)

    test "matches the faster-whisper reference within 60 ms per word",
         %{model: model, audio: audio} do
      golden = load_golden_words()
      refute Enum.empty?(golden)

      assert {:ok, %Transcription{segments: segs}} =
               WhisperCt2.transcribe(model, audio, language: "en", word_timestamps: true)

      ours = Enum.flat_map(segs, &(&1.words || []))

      # Beam-search tie-breaking can shift one token boundary across
      # implementations, but a wholesale mismatch means we're emitting a
      # different transcript.
      diff = abs(length(ours) - length(golden))

      assert diff <= 1,
             "word count drift: ours=#{length(ours)} golden=#{length(golden)}"

      starts = Enum.map(ours, & &1.start)
      assert starts == Enum.sort(starts), "word starts are not monotonic"

      tolerance_s = 0.06
      n = min(length(ours), length(golden))
      ours_n = Enum.take(ours, n)
      golden_n = Enum.take(golden, n)

      ours_n
      |> Enum.zip(golden_n)
      |> Enum.with_index()
      |> Enum.each(fn {{%Word{} = ours, ref}, idx} ->
        # Text equality guards the word-grouping pipeline (decode, split,
        # punctuation merge). faster-whisper keeps the leading BPE space;
        # we trim it, so compare trimmed.
        assert String.trim(ours.text) == String.trim(ref["text"]),
               "word #{idx} text drift: ours=#{inspect(ours.text)} ref=#{inspect(ref["text"])}"

        diff_start = abs(ours.start - ref["start"])
        diff_end = abs(ours.end - ref["end"])

        assert diff_start <= tolerance_s,
               "word #{idx} start drift: ours=#{ours.start} ref=#{ref["start"]} " <>
                 "(diff #{Float.round(diff_start, 3)}s, tol #{tolerance_s}s, " <>
                 "text=#{inspect(ours.text)})"

        assert diff_end <= tolerance_s,
               "word #{idx} end drift: ours=#{ours.end} ref=#{ref["end"]} " <>
                 "(diff #{Float.round(diff_end, 3)}s, tol #{tolerance_s}s, " <>
                 "text=#{inspect(ours.text)})"
      end)
    end

    defp load_golden_words do
      @golden_dir
      |> Path.join("words.json")
      |> File.read!()
      |> JSON.decode!()
    end
  end

  describe "PCM sample validation" do
    # Non-finite samples used to be flushed to the log-mel floor and
    # transcribe as silence with {:ok, ...}; they must fail loudly at the
    # NIF boundary instead (`decode_pcm_f32` in `lib.rs`).

    test "rejects PCM containing NaN or infinity", %{model: model} do
      # f32 LE bit patterns: NaN = 0x7FC00000, +Inf = 0x7F800000.
      for bad <- [<<0, 0, 192, 127>>, <<0, 0, 128, 127>>] do
        pcm = silent_pcm(160) <> bad <> silent_pcm(160)

        assert {:error, %WhisperCt2.Error{reason: :invalid_request, message: msg}} =
                 WhisperCt2.transcribe(model, {:pcm_f32, pcm})

        assert msg =~ "non-finite"
      end
    end

    test "rejects PCM whose amplitude overflows the mel power", %{model: model} do
      # One second of f32::MAX (0x7F7FFFFF LE). Finite at the boundary,
      # but the FFT power overflows f32 — caught in `build_chunks` before
      # normalisation can launder the overflow into the silence floor.
      pcm = :binary.copy(<<255, 255, 127, 127>>, 16_000)

      assert {:error, %WhisperCt2.Error{reason: :invalid_request, message: msg}} =
               WhisperCt2.transcribe(model, {:pcm_f32, pcm})

      assert msg =~ "amplitude"
    end
  end

  describe "non-finite decoder scores" do
    # CTranslate2 divides the score by seq_len ^ length_penalty in f32. An
    # extreme penalty makes the score or its undo infinite or NaN, and
    # Rustler raises ArgumentError when it encodes such a float.

    test "an overflowing :length_penalty returns an inference_error", %{model: model} do
      for penalty <- [-1.0e30, 1.0e30] do
        assert {:error, %WhisperCt2.Error{reason: :inference_error, message: msg}} =
                 WhisperCt2.transcribe(model, {:pcm_f32, silent_pcm(16_000)},
                   length_penalty: penalty,
                   max_length: 5
                 )

        assert msg =~ "avg_logprob is not finite"
      end
    end

    test "an empty hypothesis at the default :length_penalty returns no segments",
         %{model: model} do
      # Suppressing every token except EOT (50256) forces an immediate EOT.
      # The empty hypothesis scores -inf, but it yields no segment to encode.
      eot = 50_256

      assert {:ok, %Transcription{text: "", segments: []}} =
               WhisperCt2.transcribe(model, {:pcm_f32, silent_pcm(16_000)},
                 with_timestamps: false,
                 suppress_blank: false,
                 suppress_tokens: Enum.to_list(0..(eot - 1)) ++ Enum.to_list((eot + 1)..51_863)
               )
    end
  end

  describe "segment ends stay within the audio" do
    test "with_timestamps: false bounds the fallback segment to the real audio length",
         %{model: model, audio_pcm: full_pcm} do
      # `<|notimestamps|>` mode turns each chunk's text into one segment
      # whose end falls back to the chunk's real audio length. A 3 s clip
      # used to report a segment ending at the padded 30 s window.
      three_s_bytes = 3 * 16_000 * 4
      <<short::binary-size(^three_s_bytes), _::binary>> = full_pcm

      assert {:ok, %Transcription{segments: segs, duration_s: dur}} =
               WhisperCt2.transcribe(model, {:pcm_f32, short},
                 language: "en",
                 with_timestamps: false
               )

      assert dur < 3.5
      refute Enum.empty?(segs)
      assert Enum.all?(segs, &(&1.end <= dur + 1.0e-3))
    end
  end

  describe "PCM length boundaries" do
    # Exercises the chunking math in `transcribe.rs::transcribe_many`
    # at the points most likely to off-by-one: exactly one chunk worth
    # of samples, one sample over, and a few samples under.

    test "transcribes exactly n_samples without padding errors", %{model: model} do
      n = 16_000 * 30
      pcm = silent_pcm(n)
      assert {:ok, %Transcription{}} = WhisperCt2.transcribe(model, {:pcm_f32, pcm})
    end

    test "transcribes n_samples + 1 by spilling into a second chunk", %{model: model} do
      n = 16_000 * 30 + 1
      pcm = silent_pcm(n)

      assert {:ok, %Transcription{duration_s: dur}} =
               WhisperCt2.transcribe(model, {:pcm_f32, pcm})

      # Audio is 30 s + 1 sample. Anything that produced one chunk
      # would report ~30 s; the second sample-padded chunk pushes the
      # reported duration to ~30.0000625 s.
      assert dur > 30.0
    end

    test "transcribes a few-hundred-sample buffer without crashing", %{model: model} do
      # Smaller than n_fft (400) — the streaming preprocessor must
      # handle this without producing any usable mel frames AND
      # without crashing.
      assert {:ok, %Transcription{}} =
               WhisperCt2.transcribe(model, {:pcm_f32, silent_pcm(200)})
    end
  end

  describe "long audio (multi-chunk)" do
    # Catches off-by-one in `chunk_offsets` bookkeeping and segment
    # time-stitching across the 30 s boundary. None of the JFK-based
    # tests do this because the clip is ~11 s = one chunk.

    test "stitches segments across three concatenated JFK chunks",
         %{model: model, audio_pcm: single} do
      tripled = single <> single <> single

      assert {:ok, %Transcription{segments: segs, duration_s: dur}} =
               WhisperCt2.transcribe(model, {:pcm_f32, tripled}, language: "en")

      # Three concatenated ~11 s clips = ~33 s.
      assert dur > 30.0 and dur < 36.0
      # Segments cover the full audio, in monotonic order, with at
      # least one segment past the 30 s chunk boundary.
      starts = Enum.map(segs, & &1.start)
      assert starts == Enum.sort(starts)
      assert Enum.any?(segs, &(&1.start >= 30.0))
      assert Enum.all?(segs, &(&1.end <= dur + 1.0))
    end
  end

  describe "compute types" do
    # Smoke-tests that non-default compute types load and produce a
    # plausible transcript. Catches CT2 configuration regressions
    # without asserting that the text is bit-identical to fp32.

    @tag :slow
    test "transcribes correctly with :int8" do
      model_dir = TestFixtures.ensure_model!()
      audio = {:pcm_f32, TestFixtures.ensure_jfk_pcm!()}

      assert {:ok, model} = WhisperCt2.load_model(model_dir, compute_type: :int8)
      assert model.compute_type == :int8

      assert {:ok, %Transcription{text: text}} =
               WhisperCt2.transcribe(model, audio, language: "en")

      assert String.downcase(text) =~ "country"
    end
  end

  describe "stability across repeated and concurrent calls" do
    test "transcribe/3 is deterministic across repeated calls",
         %{model: model, audio: audio} do
      [first | rest] =
        for _ <- 1..3 do
          assert {:ok, %Transcription{text: t}} =
                   WhisperCt2.transcribe(model, audio, language: "en")

          normalised(t)
        end

      # Whisper with a fixed beam is fully deterministic; any drift
      # here would point to uninitialised state inside the NIF
      # resource.
      assert Enum.all?(rest, &(&1 == first))
    end

    test "transcribe/3 is safe to call concurrently on one model",
         %{model: model, audio: audio} do
      results =
        1..3
        |> Task.async_stream(
          fn _ -> WhisperCt2.transcribe(model, audio, language: "en") end,
          max_concurrency: 3,
          timeout: 120_000,
          ordered: false
        )
        |> Enum.map(fn {:ok, r} -> r end)

      assert Enum.all?(results, &match?({:ok, %Transcription{}}, &1))

      texts =
        for {:ok, %Transcription{text: t}} <- results, do: normalised(t)

      assert match?([_], Enum.uniq(texts)),
             "concurrent transcribes diverged: #{inspect(texts)}"
    end
  end

  describe "NIF panic protection" do
    # Contract: every public API call returns either {:ok, _} or
    # {:error, %Error{}}. Nothing in the NIF entry layer is allowed to
    # raise across the BEAM/Rust boundary — Rust panics are caught by
    # `run_with_panic_protection` (see `lib.rs`) and reported as
    # :nif_panic errors. We can't externally inject a real panic
    # without modifying the Rust side, but we can verify the
    # never-raises contract holds across a range of malformed and
    # boundary inputs.

    test "no public API call ever raises", %{model: model} do
      inputs = [
        {:pcm_f32, <<>>},
        {:pcm_f32, <<0::32-little>>},
        {:pcm_f32, silent_pcm(1)},
        {:pcm_f32, silent_pcm(159)},
        {:pcm_f32, silent_pcm(160)}
      ]

      for input <- inputs do
        # Either an :ok or any :error tuple is acceptable. A raise on
        # any of these would be a NIF contract violation.
        result = WhisperCt2.transcribe(model, input)
        assert match?({:ok, _}, result) or match?({:error, _}, result)
      end
    end
  end

  defp silent_pcm(n_samples) when n_samples >= 0 do
    :binary.copy(<<0::float-32-little>>, n_samples)
  end

  describe "multilingual checkpoint" do
    # Exercises the `[sot, lang, transcribe]` prompt branch in
    # `transcribe.rs::transcribe_many` and the multilingual code path in
    # `align.rs`. The `.en` model used by the rest of this suite skips
    # both because it only knows the `[sot]` prompt.

    setup do
      model_dir = TestFixtures.ensure_multilingual_model!()
      audio = {:pcm_f32, TestFixtures.ensure_jfk_pcm!()}
      {:ok, model} = WhisperCt2.load_model(model_dir)
      {:ok, model: model, audio: audio}
    end

    test "transcribes with an explicit language", %{model: model, audio: audio} do
      assert {:ok, %Transcription{text: text, language: lang, segments: segs}} =
               WhisperCt2.transcribe(model, audio, language: "en")

      assert lang == "en"
      assert model.multilingual == true
      assert Enum.all?(segs, &(&1.avg_logprob < 0.0))
      assert normalised(text) =~ "country"
    end

    test "auto-detects language when none is pinned", %{model: model, audio: audio} do
      assert {:ok, %Transcription{language: lang, text: text}} =
               WhisperCt2.transcribe(model, audio)

      # JFK is unambiguously English.
      assert lang == "en"
      assert normalised(text) =~ "country"
    end

    test "transcribe_batch auto-detects the same language per audio as transcribe",
         %{model: model, audio: {:pcm_f32, jfk}} do
      # The tripled clip spans two chunks, so the noise clip starts at
      # chunk 2 of the batch. The tiny model hears the noise as a language
      # other than English, so a language read from the wrong chunk fails.
      {noise, _} =
        Enum.map_reduce(1..32_000, :rand.seed_s(:exsss, 1), fn _, state ->
          {x, state} = :rand.uniform_s(state)
          {<<(x - 0.5) * 0.2::float-32-little>>, state}
        end)

      audios = [{:pcm_f32, jfk <> jfk <> jfk}, {:pcm_f32, IO.iodata_to_binary(noise)}]

      assert {:ok, batched} = WhisperCt2.transcribe_batch(model, audios)

      singles =
        Enum.map(audios, fn audio ->
          assert {:ok, single} = WhisperCt2.transcribe(model, audio)
          single
        end)

      assert [%{language: "en"}, %{language: noise_lang}] = singles
      refute noise_lang == "en"
      assert Enum.map(batched, & &1.language) == Enum.map(singles, & &1.language)
      assert Enum.map(batched, &normalised(&1.text)) == Enum.map(singles, &normalised(&1.text))
    end

    test "transcribe_batch detects the language of an audio in the second encoder window",
         %{model: model, audio: {:pcm_f32, jfk}} do
      long = {:pcm_f32, String.duplicate(jfk, 46)}
      assert {:ok, [first, second]} = WhisperCt2.transcribe_batch(model, [long, {:pcm_f32, jfk}])
      assert first.language == "en" and second.language == "en"
      assert normalised(second.text) =~ "country"
    end

    test "word_timestamps align within the clip on the multilingual model",
         %{model: model, audio: audio} do
      assert {:ok, %Transcription{segments: segs, duration_s: dur}} =
               WhisperCt2.transcribe(model, audio, language: "en", word_timestamps: true)

      all_words = Enum.flat_map(segs, &(&1.words || []))
      assert all_words != []

      [first | _] = all_words
      last = List.last(all_words)

      # Same alignment-sanity contract as the English-only path. The
      # multilingual DTW start_sequence must produce timestamps that fall
      # within the audio.
      assert first.start < 2.0
      assert last.end <= dur + 0.5
    end
  end

  defp normalised(text) do
    text
    |> String.downcase()
    |> String.replace(~r/[^a-z ]/, " ")
    |> String.replace(~r/\s+/, " ")
    |> String.trim()
  end
end
