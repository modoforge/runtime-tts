# tts-voxcpm runtime

[中文文档](README.zh-CN.md)

Standalone local [VoxCPM](https://github.com/openbmb/voxcpm) runtime for ModoForge. It keeps the main repo free from `voxcpm`, PyTorch, and audio stack imports by exposing synthesis, reference cloning, instruction voice design, manifest, and model-prefetch operations through a small CLI/server boundary.

Use provider name `voxcpm` from the main ModoForge CLI.

## Profiles

| Profile | Backend | Use case |
| --- | --- | --- |
| `cpu` | PyTorch CPU | Portable default profile. |
| `cuda` | PyTorch CUDA | NVIDIA GPU inference. |

```bash
runtimes/tts-voxcpm/scripts/install.sh cpu
runtimes/tts-voxcpm/scripts/install.sh cuda --cuda cu124
```

```bash
modoforge translate input.mp4 \
  --source-lang en --target-lang zh \
  --llm-api-key "$LLM_API_KEY" \
  --tts-provider voxcpm \
  --tts-device cuda \
  --tts-model openbmb/VoxCPM2
```

## Dependencies

The runtime installs VoxCPM from PyPI and preinstalls profile-specific PyTorch wheels first, so CPU/CUDA builds resolve the intended torch packages.

| Package | Policy |
| --- | --- |
| `voxcpm` | `voxcpm>=2.0.3,<3` |
| `torch` / `torchaudio` | `>=2.5`, installed from the CPU or CUDA PyTorch index |
| `soundfile` | direct runtime dependency for audio writing |

System images also install `ffmpeg`, `libsndfile1`, `sox`, and `libsox-fmt-all`.

## Models

| Model | Notes |
| --- | --- |
| `openbmb/VoxCPM2` | Default and recommended model. VoxCPM2 outputs 48 kHz audio. |
| `openbmb/VoxCPM1.5` | Older upstream model family. |
| `openbmb/VoxCPM-0.5B` | Legacy checkpoint entry for compatibility. |

Default model: `openbmb/VoxCPM2`.

VoxCPM does not expose named preset voices through this runtime. Use reference audio for cloning or natural-language `--instructions` for voice/style design.

## Cache Layout

Local launchers and Docker images use the per-runtime domain cache:

| Variable | Path shape |
| --- | --- |
| `MODOFORGE_MODELS_DIR` | model/cache root |
| `HF_HOME` | `$MODOFORGE_MODELS_DIR/tts_voxcpm/_cache/huggingface` |
| `HF_HUB_CACHE` | `$MODOFORGE_MODELS_DIR/tts_voxcpm/_cache/huggingface/hub` |
| `TORCH_HOME` | `$MODOFORGE_MODELS_DIR/tts_voxcpm/_cache/torch` |
| `MODELSCOPE_CACHE` | `$MODOFORGE_MODELS_DIR/tts_voxcpm/_cache/modelscope` |
| `XDG_CACHE_HOME` | `$MODOFORGE_MODELS_DIR/tts_voxcpm/_cache` |

## CLI

### Synthesize

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --model openbmb/VoxCPM2 \
  --device cuda:0 \
  --input "Hello from VoxCPM" \
  --output /abs/out.wav
```

Reference cloning:

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --input "A cloned voice line" \
  --output /abs/out.wav \
  --reference-audio /abs/reference.wav
```

Hi-fi prompt cloning:

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --input "Continue in the same voice" \
  --output /abs/out.wav \
  --prompt-audio /abs/prompt.wav \
  --prompt-text "Exact transcript of the prompt audio"
```

Instruction voice/style control:

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --input "Welcome to the story" \
  --output /abs/out.wav \
  --instructions "A calm middle-aged narrator with a warm tone"
```

Key flags:

| Flag | Description |
| --- | --- |
| `--provider voxcpm` | Provider id. |
| `--model <id-or-path>` | VoxCPM model id or local path; default `openbmb/VoxCPM2`. |
| `--device <device>` | Passed to `VoxCPM.from_pretrained`; default `cpu`. |
| `--input <text>` | Text content to synthesize. |
| `--output <path>` | Absolute output audio path. |
| `--instructions <text>` | Natural-language voice/style instruction, prepended to text as `(instructions)`. |
| `--reference-audio <path>` | Reference audio for controllable cloning. |
| `--reference-text <text>` | Reference transcript; also used as prompt text when prompt audio is omitted. |
| `--prompt-audio <path>` / `--prompt-text <text>` | Prompt audio and exact transcript for continuation/hi-fi cloning. |
| `--cfg-value <float>` | Guidance scale, default `2.0`. |
| `--inference-timesteps <int>` | Diffusion steps, default `10`. |
| `--normalize` / `--no-normalize` | Toggle text normalization; default off. |
| `--denoise` / `--no-denoise` | Toggle denoising; default off. |
| `--retry-badcase` / `--no-retry-badcase` | Retry abnormal generations; default on. |
| `--optimize` / `--no-optimize` | Load-time optimization; default on. |
| `--load-denoiser` / `--no-load-denoiser` | Load optional denoiser; default off. |
| `--extra-inference-args KEY=VALUE` | Repeatable extra `VoxCPM.generate` kwargs. |

### Clone

`clone` creates a reusable reference descriptor. It copies the reference audio into the artifact directory and emits JSON on stdout.

```bash
modoforge-tts-voxcpm-runtime clone \
  --provider voxcpm \
  --reference-audio /abs/reference.wav \
  --reference-text "Reference transcript" \
  --artifact-dir /abs/voice-artifacts
```

Descriptor mode: `reference-zero-shot`.

### Design

`design` creates a stateless instruction descriptor for upper layers.

```bash
modoforge-tts-voxcpm-runtime design \
  --provider voxcpm \
  --instructions "A cheerful young narrator with clear diction" \
  --artifact-dir /abs/voice-artifacts
```

Descriptor mode: `instruction-zero-shot`.

### Manifest and Models

```bash
modoforge-tts-voxcpm-runtime manifest provider --provider voxcpm
modoforge-tts-voxcpm-runtime models list --provider voxcpm
modoforge-tts-voxcpm-runtime models prefetch --provider voxcpm
```

## Docker

```bash
docker build -f build/images/runtime.dockerfile \
  --build-arg RUNTIME_NAME=tts-voxcpm \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.6.0-py3.11-cpu-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.6.0-py3.11-cpu-ffmpeg6.1.6 \
  --build-arg RUNTIME_PROFILE=cpu \
  -t modoforge/tts-voxcpm-runtime:cpu runtimes/tts-voxcpm

docker run --rm \
  -v "$PWD:/work" \
  -v "$HOME/.modoforge/models:/models" \
  modoforge/tts-voxcpm-runtime:cpu \
  synthesize --provider voxcpm \
    --model openbmb/VoxCPM2 \
    --device cpu --input "Hello from VoxCPM" --output /work/out.wav
```
