# tts-cosyvoice runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone CosyVoice TTS runtime for the ModoForge project. The runtime is
intentionally isolated from the main codebase and is consumed only through an
explicit CLI contract.

## Engineering practices

- Pure CLI boundary; no RPC, no HTTP and no JSON protocol between the host and
  the runtime.
- Every operational parameter is passed via explicit flags so calls remain
  reproducible and easy to audit.
- Heavy ML dependencies (`torch`, `transformers`, `modelscope`, `diffusers`,
  ...) live in this package only and never leak into the caller's environment.
- Host venv and Docker image are equivalent delivery forms built from the same
  runtime package.
- Model weights live under the shared `$MODOFORGE_MODELS_DIR/tts_cosyvoice/`
  asset root; source checkouts tied to the runtime venv stay under the active
  install's `third_party/` directory.
- Uses the current upstream CosyVoice `AutoModel` entrypoint and inference
  dependency set. Hardware variants are managed via separate venv profiles,
  not via extras.

## Profiles

| Profile         | Backend                                      |
| --------------- | -------------------------------------------- |
| `cpu`           | CPU torch                                    |
| `cuda`          | CUDA torch selected by `--cuda <tag>`        |
| `apple-silicon` | macOS arm64 torch / MPS                      |
| `deepspeed`     | CUDA torch selected by `--cuda <tag>` + DeepSpeed extra (Linux) |

Install:

```bash
runtimes/tts-cosyvoice/scripts/install/install.sh cpu
runtimes/tts-cosyvoice/scripts/install/install.sh cuda --cuda cu121
runtimes/tts-cosyvoice/scripts/install/install.sh apple-silicon
runtimes/tts-cosyvoice/scripts/install/install.sh deepspeed --cuda cu121
```

Each profile lives under
`~/.modoforge/runtimes/tts-cosyvoice/<profile>/.venv` and is independent of
all other profiles. Adding a profile never modifies an existing one, and all
profiles expose the same CLI contract.

`--cuda` follows the same convention as the other torch-based `tts-*`
runtimes. It selects the PyTorch wheel index before installing the runtime
extra. Because CosyVoice currently pins `torch==2.3.1` / `torchaudio==2.3.1`,
the default CUDA tag is `cu121`.
On Linux x86-64, `cu121` also selects Microsoft's CUDA 12 build of ONNX
Runtime 1.18.0. The `cu118` profile uses the CUDA 11 wheel from PyPI.

## Provider and models

| Provider     | Kind | Extras       | Notes                                      |
| ------------ | ---- | ------------ | ------------------------------------------ |
| `cosyvoice` | TTS  | `[cosyvoice]`| SFT, zero-shot clone, cross-lingual, instruct2 |

Supported model identifiers in this runtime:

| Provider     | Supported models |
| ------------ | ---------------- |
| `cosyvoice` | `iic/CosyVoice2-0.5B`, `iic/CosyVoice-300M-SFT`, `iic/CosyVoice-300M`, `iic/CosyVoice-300M-Instruct`, `FunAudioLLM/CosyVoice2-0.5B`, `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` |

`cosyvoice` is the ModoForge provider id. The implementation itself is
model-family aware and uses CosyVoice's upstream `AutoModel` selector —
CosyVoice 1 (`cosyvoice.yaml`), CosyVoice 2
(`cosyvoice2.yaml`) and Fun-CosyVoice 3 (`cosyvoice3.yaml`) checkpoints are
all dispatched correctly without changing the runtime contract.

## Provider/model capability matrix

| Model | Voice presets / voice source | Emotion/style presets | Language / mode presets | Runtime knobs |
| ----- | ---------------------------- | --------------------- | ----------------------- | ------------- |
| `iic/CosyVoice2-0.5B` | Official ModelScope tree has no shipped `spk2info.pt`, so there is no fixed built-in SFT voice list to document for the base checkpoint. Use zero-shot prompt via `--reference-audio` + `--reference-text-file`, persisted prompt via `--zero-shot-spk-id`, or portable descriptor via `clone`. | No fixed emotion enum. Free-form style is controlled by `--mode instruct2` + `--instructions` + `--reference-audio`. | `--mode auto|zero-shot|cross-lingual|instruct2`; `sft` only if a compatible checkpoint/user-registered speaker table is present. | `--sample-rate`, `--stream`, `--speed`, `--text-frontend/--no-text-frontend`, `--prompt-cache-dir`, `--load-jit`, `--load-trt`, `--load-vllm`, `--fp16/--no-fp16`, `--trt-concurrent`, `--inference-arg`. |
| `FunAudioLLM/CosyVoice2-0.5B` | Official Hugging Face tree has no shipped `spk2info.pt`; no fixed built-in SFT voice ids. Same zero-shot / persisted speaker / descriptor surface as above. | Same free-form `instruct2` control; no named emotion preset enum. | `auto`, `zero-shot`, `cross-lingual`, `instruct2`; `sft` only with a compatible speaker table. | Same as above. |
| `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | Official ModelScope and Hugging Face trees have no shipped `spk2info.pt`; no fixed built-in SFT voice ids. Same zero-shot / persisted speaker / descriptor surface as above. | Same free-form `instruct2` control; no named emotion preset enum. | `auto`, `zero-shot`, `cross-lingual`, `instruct2`; `sft` only with a compatible speaker table. | Same as above. |
| `iic/CosyVoice-300M-SFT` | Official ModelScope `spk2info.pt` ships seven SFT voice ids: `中文女`, `中文男`, `日语男`, `粤语女`, `英文女`, `英文男`, `韩语女`. Select with `--voice` or inspect with `voices list`. | No free-form instruction path; no emotion preset enum. | `--mode sft` (or `auto` with `--voice`). | `--sample-rate`, `--stream`, `--speed`, `--text-frontend/--no-text-frontend`, engine / inference pass-through. |
| `iic/CosyVoice-300M` | Zero-shot prompt, cross-lingual prompt, persisted `--zero-shot-spk-id`, and `voice-convert` timbre reference. | No fixed emotion enum; style follows prompt/reference audio. | `auto`, `zero-shot`, `cross-lingual`; `voice-convert` for timbre transfer. | `--stream`, `--speed`, `--text-frontend`, `--load-jit`, `--load-trt`, `--load-vllm`, `--fp16`, `--trt-concurrent`, `--inference-arg`. |
| `iic/CosyVoice-300M-Instruct` | Official ModelScope `spk2info.pt` ships the same seven SFT voice ids: `中文女`, `中文男`, `日语男`, `粤语女`, `英文女`, `英文男`, `韩语女`. No reference audio is required for CosyVoice 1 instruct mode. | Free-form style/emotion instruction via `--mode instruct` + `--instructions` + `--voice`. | `auto`, `sft`, `instruct`. | Same common CosyVoice flags and pass-through kwargs. |

Official voice-source check, last verified 2026-05-03:

- `iic/CosyVoice-300M-SFT` and `iic/CosyVoice-300M-Instruct`: downloaded
  `spk2info.pt` from ModelScope and parsed the speaker-table keys; the complete
  preset list is `中文女`, `中文男`, `日语男`, `粤语女`, `英文女`, `英文男`, `韩语女`.
- `iic/CosyVoice2-0.5B`, `FunAudioLLM/CosyVoice2-0.5B` and
  `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`: official repository trees were checked
  on ModelScope / Hugging Face and do not ship `spk2info.pt`; these checkpoints
  therefore have no fixed built-in SFT voice ids in their official release
  assets.

For any custom or future checkpoint, the authoritative runtime command remains
`voices list --provider cosyvoice --model <model> --device <device>` after the
model is pulled.

## Dependencies

The `[cosyvoice]` extra in [pyproject.toml](pyproject.toml) pins exactly the
inference subset of upstream
[`FunAudioLLM/CosyVoice/requirements.txt`](https://github.com/FunAudioLLM/CosyVoice/blob/main/requirements.txt)
(`torch==2.3.1`, `torchaudio==2.3.1`, `transformers==4.51.3`,
`modelscope==1.20.0`, `HyperPyYAML==1.2.3`, `diffusers==0.29.0`, `lightning==2.2.4`,
`onnxruntime==1.18.0`, `wetext==0.0.4`, `x-transformers==2.11.24`, …).
Server/UI packages from upstream (`fastapi`, `gradio`, `uvicorn`, …) are
intentionally omitted because this runtime exposes only a CLI.

The host installer and image hook install `setuptools<81` before
`openai-whisper==20231117`. The legacy sdist is then installed without build
isolation so it can use build tooling that still provides `pkg_resources`.

Optional extras follow upstream too:

| Extra        | Purpose                                                       |
| ------------ | ------------------------------------------------------------- |
| `cosyvoice`  | Required inference deps (always installed by `scripts/install/install.sh`) |
| `deepspeed`  | Linux + CUDA accelerator (`deepspeed==0.15.1`)                |
| `trt`        | TensorRT-LLM acceleration (`tensorrt-cu12==10.13.3.9`, Linux) |
| `server`     | Upstream FastAPI/Gradio demo packages — **not used** by this runtime |

## Third-party sources

CosyVoice and its `Matcha-TTS` dependency are not on PyPI. Both must be
checked out under `<install_root>/third_party/`:

```text
<install_root>/third_party/
  CosyVoice/        # https://github.com/FunAudioLLM/CosyVoice (recursive)
  Matcha-TTS/       # https://github.com/shivammehta25/Matcha-TTS
```

`scripts/install/install.sh` clones these repositories automatically when they are
missing. If GitHub is blocked or slow, set `MODOFORGE_GITHUB_MIRROR` to route
the clone through a mirror, for example:

```bash
MODOFORGE_GITHUB_MIRROR=https://gh-proxy.com/ \
  runtimes/tts-cosyvoice/scripts/install/install.sh cuda --cuda cu121
```

The Docker images clone the same sources automatically at build time.

## Voice, style and cloning

This runtime exposes CosyVoice's full voice cloning and customization surface.
Each capability is selectable from the CLI without touching code, and each one
maps 1:1 to an upstream `cosyvoice.cli.cosyvoice` inference method:

| Capability                          | Mode / subcommand        | Upstream method              | Models                                                  |
| ----------------------------------- | ------------------------ | ---------------------------- | ------------------------------------------------------- |
| SFT preset voices                   | `synthesize --mode sft`  | `inference_sft`              | `*-300M-SFT`, `CosyVoice2-0.5B`, `Fun-CosyVoice3`       |
| Zero-shot voice cloning             | `synthesize --mode zero-shot`     | `inference_zero_shot` | All checkpoints                                         |
| Cross-lingual cloning (audio-only)  | `synthesize --mode cross-lingual` | `inference_cross_lingual` | All checkpoints                                  |
| Instruct voice design (CosyVoice 1) | `synthesize --mode instruct`      | `inference_instruct`  | `iic/CosyVoice-300M-Instruct`                           |
| Instruct voice design (CosyVoice 2/3) | `synthesize --mode instruct2`   | `inference_instruct2` | `CosyVoice2-0.5B`, `Fun-CosyVoice3`                     |
| Voice conversion (timbre transfer)  | `voice-convert`          | `inference_vc`               | `iic/CosyVoice-300M` and other CosyVoice 1 checkpoints  |
| Persisted zero-shot speakers        | `voices register`        | `add_zero_shot_spk` + `save_spkinfo` | All checkpoints                                |
| List shipped SFT speakers           | `voices list`            | `list_available_spks`        | All checkpoints                                         |
| Freeze a portable voice descriptor  | `clone`                  | (n/a — JSON sidecar)         | All checkpoints                                         |

Quick recipes:

- **SFT preset voice**: `synthesize --voice <spk_id>` against an SFT-capable
  model. Use `voices list --model <id>` to discover the available speakers.
- **Zero-shot cloning**: pass `--reference-audio` plus `--reference-text-file`
  (the prompt audio together with its exact transcript). `clone` freezes that
  pair into a portable ModoForge voice JSON.
- **Cross-lingual cloning**: pass `--mode cross-lingual` with only
  `--reference-audio` (no transcript needed) — useful when the prompt and
  the target language differ.
- **Instruct voice design (v2/v3)**: pass `--mode instruct2`,
  `--instructions`, and `--reference-audio` to use the CosyVoice2/3
  `inference_instruct2` path (e.g. *"speak slowly with a calm tone"*).
- **Instruct voice design (v1)**: pass `--mode instruct`, `--voice <spk_id>`,
  and `--instructions` against a `*-Instruct` checkpoint.
- **Voice conversion**: use `voice-convert --source-audio <src> --reference-audio <ref>`
  to keep the source content and copy the reference timbre. Requires a
  CosyVoice 1 checkpoint that exposes `inference_vc`.
- **Stable zero-shot speakers**: run `voices register --reference-audio …
  --zero-shot-spk-id studio-001` once; afterwards `synthesize --zero-shot-spk-id
  studio-001` reuses the registered prompt without re-uploading audio.
- **Prompt cache descriptors**: `clone --prompt-cache-dir <dir>` materializes
  `reference.wav`, `reference.txt`, and `modoforge_voice_cache.json` next to
  the voice profile, so the main ModoForge process can carry an opaque voice
  token while the runtime still receives explicit file paths.

### Multi-speaker command examples

List speakers shipped with an SFT checkpoint:

```bash
modoforge-tts-cosyvoice-runtime voices list \
  --provider cosyvoice \
  --model iic/CosyVoice-300M-SFT \
  --device cuda
```

Synthesize with a built-in SFT speaker:

```bash
modoforge-tts-cosyvoice-runtime synthesize \
  --provider cosyvoice \
  --model iic/CosyVoice-300M-SFT \
  --device cuda \
  --mode sft \
  --voice 中文女 \
  --text-file /abs/text.txt \
  --output /abs/out.wav
```

Register and reuse a stable zero-shot speaker:

```bash
modoforge-tts-cosyvoice-runtime voices register \
  --provider cosyvoice \
  --model iic/CosyVoice2-0.5B \
  --device cuda \
  --reference-audio /abs/alice.wav \
  --reference-text-file /abs/alice.txt \
  --zero-shot-spk-id alice

modoforge-tts-cosyvoice-runtime synthesize \
  --provider cosyvoice \
  --model iic/CosyVoice2-0.5B \
  --device cuda \
  --mode zero-shot \
  --zero-shot-spk-id alice \
  --text-file /abs/text.txt \
  --output /abs/alice.wav
```

Render a native multi-speaker segment batch without mixing:

```json
{
  "defaults": {"mode": "sft"},
  "segments": [
    {"id": "narrator", "text": "欢迎。", "voice": "中文女"},
    {"id": "guest", "text": "你好。", "mode": "zero-shot", "zero_shot_spk_id": "alice"}
  ]
}
```

```bash
modoforge-tts-cosyvoice-runtime synthesize-segments \
  --provider cosyvoice \
  --model iic/CosyVoice-300M-SFT \
  --device cuda \
  --input-json /abs/dialogue.json \
  --output-dir /abs/dialogue-wavs \
  --output-json /abs/dialogue-result.json
```

## CLI reference

All operational inputs are explicit CLI flags. File and directory arguments
that point at user data must be absolute paths; this keeps host calls
reproducible across local venv and Docker execution.

Global flags:

| Flag | Applies to | Description |
| ---- | ---------- | ----------- |
| `--version` | top-level command | Print the runtime package version. |
| `--envelope-error` | all leaf subcommands | Emit a structured JSON error envelope on stderr when the runtime catches a known error. |

### `synthesize` flags

Generic ModoForge TTS flags accepted by the single-utterance command:

| Flag | Required | Description |
| ---- | -------- | ----------- |
| `--provider cosyvoice` | yes | Runtime provider id. |
| `--model <id>` | yes | CosyVoice checkpoint id, for example `iic/CosyVoice2-0.5B`. |
| `--device <device>` | yes | Execution device forwarded to the engine, for example `cpu`, `cuda`, `cuda:0` or `mps`. |
| `--text-file /abs/text.txt` | yes | UTF-8 text to synthesize. Empty files are rejected. |
| `--output /abs/out.wav` | yes | Output WAV path; parent directories are created by the provider. |
| `--voice <spk_id>` | mode-dependent | SFT speaker id, or CosyVoice 1 instruct speaker id. |
| `--reference-audio /abs/ref.wav` | mode-dependent | Prompt/reference audio for zero-shot, cross-lingual and instruct2 modes. |
| `--reference-text-file /abs/ref.txt` | mode-dependent | Exact transcript of `--reference-audio`; required for zero-shot prompt modes. |
| `--sample-rate 24000` | no | Override output WAV sample rate; otherwise use the engine sample rate. |
| `--speed 1.0` | no | Speaking speed multiplier. Must be greater than `0`. |

CosyVoice-specific flags accepted by `synthesize`:

| Flag | Default | Forwarded to / effect |
| ---- | ------- | --------------------- |
| `--mode <mode>` | `auto` | Selects the upstream `engine.inference_*` method. Values: `auto`, `sft`, `zero-shot`, `cross-lingual`, `instruct`, `instruct2`. `auto` derives the path from supplied voice/reference/instruction flags. |
| `--instructions <text>` | — | Free-form style/emotion instruction for CosyVoice instruct and instruct2 modes. Empty files are rejected. |
| `--stream` | off | Enables CosyVoice streaming generation. |
| `--text-frontend` / `--no-text-frontend` | on | Enables or disables CosyVoice text frontend normalization. |
| `--zero-shot-spk-id <id>` | — | Uses or records a stable CosyVoice zero-shot speaker id. |
| `--prompt-cache-dir /abs/cache` | — | Materialized prompt cache directory used by cloned descriptors or registered speakers. |
| `--load-jit` | off | Requests JIT assets when the checkpoint supports them. |
| `--load-trt` | off | Requests TensorRT assets when the checkpoint supports them. |
| `--load-vllm` | off | Requests the vLLM flow when the checkpoint supports it. |
| `--fp16` / `--no-fp16` | device-derived | Overrides half-precision inference; unset lets the runtime choose from `--device`. |
| `--trt-concurrent N` | `1` | TensorRT concurrent request count. Must be greater than `0`. |
| `--inference-arg KEY=VALUE` | repeatable | Extra kwarg passed to the selected `engine.inference_*` method. VALUE is JSON-parsed when possible. |

### `synthesize-segments` flags and manifest fields

`synthesize-segments` renders one WAV per input segment and writes a result
manifest. It intentionally does not mix audio or mux video.

| Flag | Required | Description |
| ---- | -------- | ----------- |
| `--provider cosyvoice` | yes | Runtime provider id. |
| `--model <id>` | yes | Default model for segments that do not override `model`. |
| `--device <device>` | yes | Default device for segments that do not override `device`. |
| `--input-json /abs/dialogue.json` | yes | Segment manifest. Must contain a non-empty `segments` array. |
| `--output-dir /abs/wavs` | yes | Directory for per-segment WAV files. |
| `--output-json /abs/result.json` | yes | Result manifest path. |

Each segment inherits keys from the manifest-level `defaults` object, then the
segment object overrides them. Supported keys are:

| Manifest key | Required | Description |
| ------------ | -------- | ----------- |
| `id` | no | Stable segment id; used to derive the output file name. |
| `text` / `text_file` | yes | Inline text or absolute UTF-8 text-file path. |
| `model` | no | Per-segment checkpoint override. |
| `device` | no | Per-segment device override. |
| `voice` | mode-dependent | SFT or instruct speaker id. |
| `mode` | no | Same values as `synthesize --mode`; defaults to `auto`. |
| `instructions` | mode-dependent | Inline instruction text. |
| `reference_audio` | mode-dependent | Absolute reference audio path. |
| `reference_text` / `reference_text_file` | mode-dependent | Inline reference transcript or absolute file path. |
| `sample_rate` | no | Output sample-rate override. |
| `stream` | no | Boolean streaming toggle. |
| `speed` | no | Speaking speed multiplier; defaults to `1.0`. |
| `text_frontend` | no | Boolean text-frontend toggle; defaults to `true`. |
| `zero_shot_spk_id` | no | Stable zero-shot speaker id. |
| `prompt_cache_dir` | no | Absolute prompt-cache directory. |
| `load_jit`, `load_trt`, `load_vllm` | no | Boolean accelerator asset toggles. |
| `fp16` | no | Boolean half-precision override, or omitted for runtime default. |
| `trt_concurrent` | no | TensorRT concurrency; defaults to `1`. |
| `inference_args` | no | Object of selected `engine.inference_*` pass-through values. |

### `clone` flags

`clone` freezes a zero-shot prompt into a portable ModoForge voice descriptor;
it does not train a model.

| Flag | Required | Description |
| ---- | -------- | ----------- |
| `--provider cosyvoice` | yes | Runtime provider id. |
| `--model <id>` | yes | Checkpoint used to interpret the reference prompt. |
| `--device <device>` | yes | Execution device for validation/materialization. |
| `--reference-audio /abs/ref.wav` | yes | Reference audio sample. |
| `--reference-text-file /abs/ref.txt` | yes | Exact transcript of the reference audio. |
| `--voice-out /abs/voice.json` | yes | Output voice descriptor JSON. |
| `--prompt-cache-dir /abs/cache` | no | Materialize `reference.wav`, `reference.txt` and cache metadata next to the descriptor. |
| `--zero-shot-spk-id <id>` | no | Stable CosyVoice speaker id to store in the descriptor. |

### `voice-convert` flags

`voice-convert` maps to CosyVoice 1 `inference_vc`: it preserves the source
content and copies the reference timbre.

| Flag | Required | Description |
| ---- | -------- | ----------- |
| `--provider cosyvoice` | yes | Runtime provider id. |
| `--model <id>` | yes | CosyVoice 1 checkpoint that supports `inference_vc`, for example `iic/CosyVoice-300M`. |
| `--device <device>` | yes | Execution device. |
| `--source-audio /abs/source.wav` | yes | Source audio whose linguistic content is preserved. |
| `--reference-audio /abs/ref.wav` | yes | Reference audio whose timbre is copied. |
| `--output /abs/converted.wav` | yes | Output WAV path. |
| `--sample-rate 24000` | no | Output sample-rate override. |
| `--stream` | no | Enable streaming generation. |
| `--speed 1.0` | no | Speaking speed multiplier. Must be greater than `0`. |
| `--load-jit`, `--load-trt`, `--load-vllm` | no | Accelerator asset toggles. |
| `--fp16` / `--no-fp16` | no | Half-precision override. |
| `--trt-concurrent N` | no | TensorRT concurrent request count. Must be greater than `0`. |
| `--inference-arg KEY=VALUE` | no | Repeatable `engine.inference_vc(...)` pass-through. |

### Inspection and model-management flags

| Command | Flags | Description |
| ------- | ----- | ----------- |
| `voices list` | `--provider`, `--model`, `--device` | List SFT speaker ids shipped with the checkpoint. |
| `voices register` | `--provider`, `--model`, `--device`, `--reference-audio`, `--reference-text-file`, `--zero-shot-spk-id`, `--save` / `--no-save` | Register a stable zero-shot speaker into the checkpoint and optionally persist `spk2info.pt`. |
| `models pull` | `--provider`, `--model` | Download one registered model. |
| `models prefetch` | optional `--kind`, `--provider`, `--all` | Download the default model of the selected providers, or every supported model with `--all`; defaults to all providers. |
| `providers list` | none | Print provider metadata, supported models and voice capability flags. |
| `doctor` | none | Print environment, torch, third-party source and provider health diagnostics. |

### Command synopsis

```text
modoforge-tts-cosyvoice-runtime synthesize \
  --provider cosyvoice \
  --model iic/CosyVoice2-0.5B \
  --device cuda:0 \
  --text-file /abs/text.txt \
  --output /abs/out.wav \
  [--mode auto|sft|zero-shot|cross-lingual|instruct|instruct2] \
  [--voice <sft-voice>] \
  [--instructions <text>] \
  [--reference-audio /abs/ref.wav --reference-text-file /abs/ref.txt] \
  [--sample-rate 24000] \
  [--stream] \
  [--speed 1.0] \
  [--text-frontend | --no-text-frontend] \
  [--zero-shot-spk-id <id>] \
  [--prompt-cache-dir /abs/cache] \
  [--load-jit] [--load-trt] [--load-vllm] \
  [--fp16 | --no-fp16] \
  [--trt-concurrent 1] \
    [--inference-arg KEY=VALUE]...

modoforge-tts-cosyvoice-runtime clone \
  --provider cosyvoice \
  --model iic/CosyVoice2-0.5B \
  --device cpu \
  --reference-audio /abs/ref.wav \
  --reference-text-file /abs/ref.txt \
  --voice-out /abs/voice.json \
  [--prompt-cache-dir /abs/cache] \
  [--zero-shot-spk-id <id>]

modoforge-tts-cosyvoice-runtime voice-convert \
  --provider cosyvoice \
  --model iic/CosyVoice-300M \
  --device cuda:0 \
  --source-audio /abs/source.wav \
  --reference-audio /abs/voice_ref.wav \
  --output /abs/converted.wav \
  [--sample-rate 24000] [--stream] [--speed 1.0] \
  [--load-jit] [--load-trt] [--load-vllm] \
  [--fp16 | --no-fp16] [--trt-concurrent 1] \
  [--inference-arg KEY=VALUE]...

modoforge-tts-cosyvoice-runtime voices list \
  --provider cosyvoice --model iic/CosyVoice-300M-SFT --device cpu

modoforge-tts-cosyvoice-runtime voices register \
  --provider cosyvoice \
  --model iic/CosyVoice2-0.5B \
  --device cuda:0 \
  --reference-audio /abs/ref.wav \
  --reference-text-file /abs/ref.txt \
  --zero-shot-spk-id studio-001 \
  [--save | --no-save]

modoforge-tts-cosyvoice-runtime doctor
modoforge-tts-cosyvoice-runtime providers list
modoforge-tts-cosyvoice-runtime models pull \
  --provider cosyvoice --model iic/CosyVoice2-0.5B
modoforge-tts-cosyvoice-runtime models prefetch [--all]
```

CosyVoice-specific flags are intentionally available alongside the generic
ModoForge flags so callers can use new upstream capabilities without changing
the runtime contract. `--mode auto` preserves the previous behavior:
reference audio plus transcript uses zero-shot, reference audio without a
transcript uses cross-lingual, instruction plus reference audio uses
instruct2, instruction plus `--voice` uses CosyVoice 1 instruct, and
`--voice` alone uses SFT.

### Forward-compatible pass-through flags

Two repeatable escape hatches let you forward any upstream kwarg without a
runtime release:

  (i.e. CosyVoice's constructor) — use it for new constructor flags such as
  `flow_cache_size=4`.
- `--inference-arg KEY=VALUE` is passed verbatim to whichever
  `engine.inference_*` method `--mode` selects — use it for new inference
  flags such as `min_token_count=8` or `repetition_penalty=1.05`.

Each VALUE is parsed as JSON when possible (`true`/`false`/numbers/lists/
objects), otherwise it is kept as a string. Both flags are accepted on
`synthesize` and on `voice-convert`.

## License notes

CosyVoice itself is Apache-2.0, but some optional dependencies have their own
licenses; see the upstream `requirements.txt` for the canonical list. Voice
cloning of real people requires explicit consent from the speaker.
