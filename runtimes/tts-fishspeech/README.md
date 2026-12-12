# tts-fishspeech runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone [Fish Speech 3.0](https://github.com/fishaudio/fish-speech)
(**S2-Pro** and **Drama 3**) TTS runtime for ModoForge. Provides high-quality
multilingual zero-shot voice cloning, inline natural-language instructions,
and multi-speaker generation with a stable CLI surface mirroring fish-speech's
`ServeTTSRequest` schema.

## Profiles

| Profile | Backend                       | Supported models |
| ------- | ----------------------------- | ---------------- |
| `cpu`   | CPU torch                     | `fishaudio/s2-pro` |
| `cuda`  | CUDA torch (`--cuda <tag>`)   | `fishaudio/s2-pro`, `fishaudio/drama-3` |

```bash
runtimes/tts-fishspeech/scripts/install/install.sh cpu
runtimes/tts-fishspeech/scripts/install/install.sh cuda --cuda cu128
```

> `fish-speech` itself is **not** published on PyPI. [pyproject.toml](pyproject.toml)
> installs upstream 3.0 directly from
> `git+https://github.com/fishaudio/fish-speech.git@0f8a12e8a651062fdee9c33a894bdccd3a8513f1`,
> and pins `descript-audiotools` to upstream `0.7.4`
> (`git+https://github.com/descriptinc/audiotools.git@ffe03e96b4d2dfb3ddecad289a6a95a7e96cc8c6`)
> with `protobuf>=4.25.1,<5` and [constraints.txt](constraints.txt) so standard
> `pip` resolves the dependency graph and passes `pip check` without `uv`
> overrides.

The CUDA profile follows upstream fish-speech 3.0, which pins `torch==2.8.0`
and `torchaudio==2.8.0`. Use `cu128` by default; `cu126` and `cu129` are also
accepted. Older tags such as `cu124`, `cu121`, or `cu118` do not publish
torch 2.8 wheels. Image variants reuse
`ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cpu-ffmpeg6.1.6` and
`ghcr.io/modoforge/runtime-base:torch2.8.0-py3.10-cu128-ffmpeg6.1.6`.

Upstream fish-speech depends on PyAudio. On Linux/macOS, PyAudio needs the
PortAudio headers while pip builds its wheel. Install the system package first:
`sudo apt-get install -y portaudio19-dev` on Debian/Ubuntu,
`sudo dnf install -y portaudio-devel` on RHEL/Fedora, or
`brew install portaudio pkg-config` on macOS.

## Provider and models

Provider: `fishspeech`.

### Supported models

| Model                 | Family              | Status      | Notes |
| --------------------- | ------------------- | ----------- | ----- |
| `fishaudio/s2-pro`    | `fishspeech.s2`     | recommended | 4B Dual-AR model (~10.3 GB); default. Runs on CPU, MPS, or ≥24 GB GPU. |
| `fishaudio/drama-3`   | `fishspeech.drama3` | supported   | 35B-A3B MoE FP8 flagship (~38.7 GB) for multi-speaker / long-form / editing. Requires ≥48 GB NVIDIA CUDA GPU(s); no CPU, MPS, or `--compile`. |

Pull weights into the runtime's model cache:

```bash
modoforge-tts-fishspeech-runtime models pull \
  --provider fishspeech \
  --model fishaudio/s2-pro
```

The snapshot is downloaded into
`$MODOFORGE_MODELS_DIR/tts_fishspeech/<model_basename>/`. Drama 3 shares the
DAC codec (`codec.pth`) with S2-Pro and falls back to `s2-pro/codec.pth` if
omitted.

## Provider/model capability matrix

| Model | Voice presets | Emotion/style presets | Language / generation presets | Runtime knobs |
| ----- | ------------- | --------------------- | ----------------------------- | ------------- |
| `fishaudio/s2-pro` | No fixed voice list in the runtime. Uses either `--reference-audio` + `--reference-text-file`, or a pre-registered upstream `--reference-id`; `clone` writes a JSON descriptor. | Inline natural-language tags (e.g. `[whisper]`, `[excited]`) plus reference voice style. | Multilingual text is supported by the model. | `--reference-id`, `--max-new-tokens` (default `1024`), `--chunk-length` (`100`–`1000`, default `200`), `--top-p` (`0.1`–`1.0`, default `0.7`), `--top-k` (default `30`), `--repetition-penalty` (`0.9`–`2.0`, default `1.2`), `--temperature` (`0.1`–`1.0`, default `0.7`), `--seed`, `--use-memory-cache on|off`, `--normalize/--no-normalize`, `--compile`, `--fp16`, `--decoder-config-name`. |
| `fishaudio/drama-3` | Same reference-audio / `--reference-id` voice surface, plus multi-speaker `<|speaker:N|>` tags. | Inline natural-language instructions, stronger emotion, local editing and multi-turn revision. | Multilingual model. | Same knobs (except `--compile`), plus Drama 3-only `--single-chunk`, `--reference-sampling argmax|ras`, `--epsilon-cutoff`, and `--top-k 0`. |

## Voice, style and cloning

Fish Speech is a zero-shot voice cloning engine. The runtime exposes that
capability through three complementary surfaces, all on the same CLI:

| Surface | Best for | Required input |
| ------- | -------- | -------------- |
| Zero-shot reference | Direct synthesis without registry state | `--reference-audio` + `--reference-text-file` |
| Frozen descriptor | ModoForge voice registry portability | `clone --reference-audio ... --reference-text-file ... --voice-out ...` |
| Pre-registered library | Upstream Fish Speech reference store | `--reference-id <id>` |

### 1. Zero-shot reference (audio + transcript)

Supply an absolute path to a short reference clip and its transcript on every
synthesize call:

```bash
modoforge-tts-fishspeech-runtime synthesize \
  --provider fishspeech \
  --model fishaudio/s2-pro \
  --device cuda \
  --text-file /abs/path/script.txt \
  --output   /abs/path/out.wav \
  --reference-audio     /abs/path/speaker.wav \
  --reference-text-file /abs/path/speaker.txt
```

The reference audio bytes are passed to fish-speech as a
`ServeReferenceAudio(audio=..., text=...)` entry on `ServeTTSRequest.references`,
which is the upstream zero-shot cloning path.

### 2. Frozen voice profile (`clone` subcommand)

Freeze a `(reference_audio, reference_text)` pair into a small JSON descriptor
that other ModoForge stages can reference by ID:

```bash
modoforge-tts-fishspeech-runtime clone \
  --provider fishspeech \
  --model fishaudio/s2-pro \
  --device cuda \
  --reference-audio     /abs/path/speaker.wav \
  --reference-text-file /abs/path/speaker.txt \
  --voice-out           /abs/path/voices/alice.json
```

The descriptor records the absolute reference audio path, transcript, model
ID and a generated `voice_id`; it is consumed by the application layer to
re-issue synthesize calls without re-uploading the reference each time.

### 3. Pre-registered reference voice library (`--reference-id`)

Fish Speech ships a built-in `ReferenceLoader` that can persist named voices
to disk and look them up by ID at inference time
(`/v1/references/add`, `/v1/references/list`, `/v1/references/delete` in the
upstream HTTP server). Once a voice has been added to the library, the runtime
can use it directly:

```bash
modoforge-tts-fishspeech-runtime synthesize \
  --provider fishspeech \
  --model fishaudio/s2-pro \
  --device cuda \
  --text-file /abs/path/script.txt \
  --output   /abs/path/out.wav \
  --reference-id alice
```

`--reference-id` is mutually substitutable with the
`--reference-audio` + `--reference-text-file` pair: at least one of the two
mechanisms must be provided.

Manage the native reference library directly from the runtime:

```bash
modoforge-tts-fishspeech-runtime voices register \
  --provider fishspeech \
  --reference-id alice \
  --reference-audio /abs/path/alice.wav \
  --reference-text-file /abs/path/alice.txt

modoforge-tts-fishspeech-runtime voices list --provider fishspeech
modoforge-tts-fishspeech-runtime voices delete \
  --provider fishspeech \
  --reference-id alice
```

### 4. Native multi-speaker segment batch

For dialogue-style input, use `synthesize-segments`. Each segment selects a
native Fish Speech reference voice (`reference_id`) or its own reference prompt;
the runtime writes one wav per segment and a result manifest, but does not mix
or mux audio:

```json
{
  "segments": [
    {"id": "s1", "text": "Hello Alice.", "reference_id": "alice"},
    {"id": "s2", "text": "Hi Bob.", "reference_id": "bob"}
  ]
}
```

```bash
modoforge-tts-fishspeech-runtime synthesize-segments \
  --provider fishspeech \
  --model fishaudio/s2-pro \
  --device cuda \
  --input-json /abs/dialogue.json \
  --output-dir /abs/dialogue-wavs \
  --output-json /abs/dialogue-result.json
```

## CLI reference

Generic arguments shared with every Modoforge TTS runtime:

| Argument                | Notes                                                          |
| ----------------------- | -------------------------------------------------------------- |
| `--provider`            | Always `fishspeech`.                                           |
| `--model`               | HuggingFace repo ID (see *Supported models*).                  |
| `--device`              | `cpu`, `cuda`, `mps`, or `auto`.                               |
| `--text-file`           | Absolute path to UTF-8 text to synthesize.                     |
| `--output`              | Absolute path of the output WAV.                               |
| `--reference-audio`     | Absolute path to the prompt audio (zero-shot cloning).         |
| `--reference-text-file` | Absolute path to the prompt audio's transcript.                |

Fish-Speech-specific arguments forwarded to upstream
`ServeTTSRequest` / `TTSInferenceEngine`:

| Argument                  | Forwarded to                  | Description                                                     |
| ------------------------- | ----------------------------- | --------------------------------------------------------------- |
| `--reference-id`          | `ServeTTSRequest.reference_id`| Named voice from the on-disk reference library.                 |
| `--max-new-tokens`        | `ServeTTSRequest.max_new_tokens` | Cap on generated semantic tokens (default `1024`).           |
| `--chunk-length`          | `ServeTTSRequest.chunk_length`| Iterative decoding chunk size in tokens, `100`–`1000`.          |
| `--top-p`                 | `ServeTTSRequest.top_p`       | Nucleus sampling cutoff `0.1`–`1.0` (default `0.8`).            |
| `--repetition-penalty`    | `ServeTTSRequest.repetition_penalty` | Repetition penalty `0.9`–`2.0` (default `1.1`).          |
| `--temperature`           | `ServeTTSRequest.temperature` | Sampling temperature `0.1`–`1.0` (default `0.8`).               |
| `--seed`                  | `ServeTTSRequest.seed`        | Reproducible seed.                                              |
| `--use-memory-cache`      | `ServeTTSRequest.use_memory_cache` | `on` / `off` — reuse cached prompt embeddings.             |
| `--normalize` / `--no-normalize` | `ServeTTSRequest.normalize` | English/Chinese text normalization (default on).            |
| `--compile`               | `TTSInferenceEngine(compile=)`| Enable `torch.compile`; first call slower, subsequent faster.   |
| `--fp16`                  | precision selector            | Use fp16 instead of bf16 (for GPUs without bf16).               |
| `--decoder-config-name`   | `load_decoder_model(config_name=)` | Hydra config name for the DAC codec (default `modded_dac_vq`). |

Example using the engine-specific knobs:

```bash
modoforge-tts-fishspeech-runtime synthesize \
  --provider fishspeech \
  --model fishaudio/s2-pro \
  --device cuda \
  --text-file /abs/path/script.txt \
  --output   /abs/path/out.wav \
  --reference-audio     /abs/path/speaker.wav \
  --reference-text-file /abs/path/speaker.txt \
  --temperature 0.7 \
  --top-p 0.7 \
  --repetition-penalty 1.2 \
  --chunk-length 200 \
  --max-new-tokens 1024 \
  --seed 42 \
  --use-memory-cache on \
  --no-normalize \
  --compile --fp16
```

## Appendix: implementation notes

The provider mirrors `tools/run_webui.py` and
`tools/server/model_manager.py` upstream:

1. `launch_thread_safe_queue(checkpoint_path=<model_dir>, device, precision, compile)`
   spins up the LLaMA text-to-semantic worker.
2. `load_model(config_name="modded_dac_vq", checkpoint_path=<model_dir>/codec.pth, device)`
   loads the DAC codec.
3. `TTSInferenceEngine(llama_queue, decoder_model, precision, compile)` wraps
   both, and the runtime consumes
   `engine.inference(ServeTTSRequest(...))` until the `final` chunk is yielded.

The first synthesize call in a process pays the model-load cost; subsequent
calls reuse a cached `(engine, sample_rate)` tuple keyed by
`(model_dir, device, precision, compile, decoder_config)`.
