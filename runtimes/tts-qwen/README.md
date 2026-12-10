# tts-qwen runtime

[中文文档](README.zh-CN.md)

Standalone local [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) runtime for ModoForge. It keeps the main repo free from `qwen_tts`, PyTorch, and audio-stack imports by exposing a small CLI boundary around Qwen3-TTS synthesis, voice cloning, voice design, and model download.

The direct main-repo `qwen` provider remains the DashScope/API implementation. Use `--tts-provider qwen-local` to select this local runtime from the main CLI.

## Engineering practices

- **Pure CLI boundary**: the main repo invokes `modoforge-tts-qwen-runtime`; it does not import this runtime package or Qwen3-TTS dependencies.
- **Explicit flags**: model id/path, device, voice, reference audio, prompt files, text files, output paths, and generation options are all command-line flags.
- **Dependency isolation**: `qwen-tts`, PyTorch, Transformers, and audio dependencies live in this runtime venv/Docker image.
- **Cache layout**: model weights, local voice prompts, and third-party caches use `$MODOFORGE_MODELS_DIR/tts_qwen`; caches live under `$MODOFORGE_MODELS_DIR/tts_qwen/_cache`.
- **Local profiles**: CPU and CUDA profiles are installed separately; CUDA wheel selection uses `--cuda <tag>` like other Torch-based runtimes.

## Profiles

| Profile | Backend | Use case |
| --- | --- | --- |
| `cpu` | PyTorch CPU / local Qwen3-TTS | Portable default profile. |
| `cuda` | PyTorch CUDA / local Qwen3-TTS | NVIDIA GPU inference. |

Install:

```bash
runtimes/tts-qwen/scripts/install.sh cpu
runtimes/tts-qwen/scripts/install.sh cuda --cuda cu124
```

The CUDA profile also installs `flash-attn` with `--no-build-isolation` after
the matching PyTorch CUDA wheels are present. This requires the CUDA toolkit
compiler (`nvcc`) and a C++ compiler, not just the NVIDIA driver runtime; the
installer discovers `CUDA_HOME` from `nvcc` when possible, or you can set it
explicitly. Override the package constraint when needed, for example:

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
FLASH_ATTN_PACKAGE='flash-attn==2.8.3' runtimes/tts-qwen/scripts/install.sh cuda --cuda cu124
```

Set `MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=1` only when you intentionally want the
slower manual PyTorch attention path.

If pip stays at `Building wheel for flash-attn` for a long time, it is compiling
from source because no binary wheel matched the current Python / PyTorch / CUDA
combination. The installer does not set `MAX_JOBS` or `NVCC_THREADS`; tune them
explicitly if you want to control build parallelism, or skip `flash-attn` to
finish installation quickly.

Main CLI usage:

```bash
modoforge translate input.mp4 \
  --source-lang en --target-lang zh \
  --llm-api-key "$LLM_API_KEY" \
  --tts-provider qwen-local \
  --tts-device cuda \
  --tts-model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --tts-voice Vivian \
  --tts-server-batch-size 4
```

`--tts-server-batch-size` controls the runtime server's native inference
micro-batch size. For Qwen3-TTS CustomVoice requests, the server groups up to
that many compatible batch items into one upstream `generate_custom_voice()`
list call (`text` / `language` / `speaker` / `instruct`). Base clone,
VoiceDesign, voice-file, and mixed generation-option requests fall back to the
scalar synthesis path.

Every `tts-qwen` synthesize request is also written as a JSON audit document
under `$MODOFORGE_HOME/requests/tts-qwen/YYYY-MM-DD/`. The record includes the
raw request, merged `extra_body.modoforge` values, resolved per-item bags, and
the final provider kwargs, so later checks can compare `voice`, `instructions`,
`language`, `temperature`, `seed`, and other generation controls for each item.

The installer creates launcher scripts under:

```text
${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-~/.modoforge}/runtimes}/tts-qwen/<profile>/bin
```

## Dependency and framework alignment

The runtime tracks the current public Qwen3-TTS package on PyPI:

| Package/framework | Runtime policy | Notes |
| --- | --- | --- |
| `qwen-tts` | `qwen-tts>=0.1.1,<0.2` | Latest PyPI release found during the dependency audit, bounded below the next minor line. |
| `transformers` | provided by `qwen-tts` | Upstream `qwen-tts==0.1.1` pins `transformers==4.57.3`. |
| `accelerate` | provided by `qwen-tts` | Upstream `qwen-tts==0.1.1` pins `accelerate==1.12.0`. |
| `torch` / `torchaudio` | preinstalled by profile | CPU uses the PyTorch CPU index; CUDA uses `--cuda <tag>` / the matching PyTorch CUDA index. |
| `flash-attn` | CUDA profile only | Installed after PyTorch with `--no-build-isolation`; requires CUDA toolkit / `nvcc` and a C++ compiler; use `--attn-implementation flash_attention_2` for the faster attention path. |
| Audio/runtime deps | provided by `qwen-tts` and system packages | `soundfile`, `librosa`, `sox`, `onnxruntime`, `einops`; Docker images also install `ffmpeg`, `libsndfile1`, `sox`, and `libsox-fmt-all`. |

## Docker images

Docker usage follows the other local TTS runtimes: image tags map to the same profile names used by local installs.

```bash
docker build -f build/images/runtime.dockerfile \
  --build-arg RUNTIME_NAME=tts-qwen \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.6.0-py3.11-cpu-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.6.0-py3.11-cpu-ffmpeg6.1.6 \
  --build-arg RUNTIME_PROFILE=cpu \
  -t modoforge/tts-qwen-runtime:cpu runtimes/tts-qwen

docker build -f build/images/runtime-cuda-toolkit.dockerfile \
  --build-arg RUNTIME_NAME=tts-qwen \
  --build-arg BASE_IMAGE=ghcr.io/modoforge/runtime-base:torch2.6.0-py3.10-cu124-ffmpeg6.1.6 \
  --build-arg BASE_TAG=torch2.6.0-py3.10-cu124-ffmpeg6.1.6 \
  --build-arg CUDA_TOOLKIT_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04 \
  --build-arg CUDA_TOOLKIT_SOURCE=/usr/local/cuda-12.4 \
  -t modoforge/tts-qwen-runtime:cuda runtimes/tts-qwen
```

```bash
docker run --rm \
  -v "$PWD:/work" \
  -v "$HOME/.modoforge/models:/models" \
  modoforge/tts-qwen-runtime:cpu \
  synthesize --provider qwen \
    --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
    --device cpu --voice Vivian \
    --text-file /work/in.txt --output /work/out.wav
```

```bash
docker run --rm --gpus all \
  -v "$PWD:/work" \
  -v "$HOME/.modoforge/models:/models" \
  modoforge/tts-qwen-runtime:cuda \
  synthesize --provider qwen \
    --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
    --device cuda:0 --voice Vivian \
    --text-file /work/in.txt --output /work/out.wav
```

## Environment variables

Local launchers provide the active runtime and model roots; the Python runtime sets its own cache variables. `MODOFORGE_RUNTIMES_DIR` is only used by the application and installer to locate installations and is not passed to the runtime:

| Variable | Purpose |
| --- | --- |
| `MODOFORGE_HOME` | ModoForge home root; Docker defaults to `/models`. |
| `MODOFORGE_MODELS_DIR` | Shared model/cache root. |
| `MODOFORGE_TTS_QWEN_HOME` | Active `tts-qwen` runtime directory. |
| `XDG_CACHE_HOME` | Per-runtime cache root under `$MODOFORGE_MODELS_DIR/tts_qwen/_cache`. |
| `TORCH_HOME` | Per-runtime Torch cache under `$MODOFORGE_MODELS_DIR/tts_qwen/_cache/torch`. |
| `HF_HOME` | Per-runtime Hugging Face root under `$MODOFORGE_MODELS_DIR/tts_qwen/_cache/huggingface`. |
| `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` | Per-runtime Hugging Face hub cache. |
| `MODOFORGE_TTS_REQUEST_AUDIT` | Request audit toggle. Defaults to enabled; set to `0`, `false`, `no`, or `off` to disable audit JSON writes. |

## Models

| Model | Mode | Notes |
| --- | --- | --- |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | CustomVoice | Default synthesis model; use `--voice` with a preset speaker. |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | CustomVoice | Larger CustomVoice model; upstream documents natural-language instruction control. |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | Base clone | Default voice-clone model; use `--reference-audio` or `--voice-file`. |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Base clone | Larger Base model. |
| `Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign` | VoiceDesign | Default voice-design model; use `--instructions` or `design`. |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | VoiceDesign | Larger VoiceDesign model. |

Default model: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`.
Default CustomVoice speaker: `Vivian`.

## Provider/model capability matrix

Qwen3-TTS supports Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, and Italian. Use `Auto` for automatic language adaptation, or pass an explicit language through `--language` when known.

| Model family | Speaker source | Style/emotion control | Reusable voice descriptor | Runtime command |
| --- | --- | --- | --- | --- |
| CustomVoice 0.6B | 9 preset speakers | Fixed speaker timbres; text semantics still influence prosody. | No | `synthesize --voice <speaker>` |
| CustomVoice 1.7B | 9 preset speakers | Natural-language `--instructions` / upstream `instruct`, e.g. `Very happy.` or `用特别愤怒的语气说`. | No | `synthesize --voice <speaker> --instructions <text>` |
| Base 0.6B / 1.7B | Reference audio | Reference audio + transcript; `--x-vector-only` can skip transcript at lower quality. | Yes, via `clone` and `--voice-file`. | `clone`, then `synthesize --voice-file <json>` |
| VoiceDesign 0.6B / 1.7B | Natural-language voice description | Describe timbre, age, gender, accent, prosody, emotion, and scene as an inline `--instructions` string. | Yes, via `design` and `--voice-file`. | `design`, then `synthesize --voice-file <voice.pt>` |

## Preset speakers and control parameters

For CustomVoice models, upstream currently publishes 9 preset speakers:

| Speaker | Voice description | Native language |
| --- | --- | --- |
| `Vivian` | Bright, slightly edgy young female voice. | Chinese |
| `Serena` | Warm, gentle young female voice. | Chinese |
| `Uncle_Fu` | Seasoned male voice with a low, mellow timbre. | Chinese |
| `Dylan` | Youthful Beijing male voice with a clear, natural timbre. | Chinese (Beijing Dialect) |
| `Eric` | Lively Chengdu male voice with a slightly husky brightness. | Chinese (Sichuan Dialect) |
| `Ryan` | Dynamic male voice with strong rhythmic drive. | English |
| `Aiden` | Sunny American male voice with a clear midrange. | English |
| `Ono_Anna` | Playful Japanese female voice with a light, nimble timbre. | Japanese |
| `Sohee` | Warm Korean female voice with rich emotion. | Korean |

Qwen3-TTS does not expose a fixed emotion enum in the local Python API. Emotion, speaking rate, prosody, accent, and acting direction are controlled with natural language and generation kwargs:

| Parameter | Applies to | Examples / notes |
| --- | --- | --- |
| `--voice` | CustomVoice | One of the preset speakers above. |
| `--instructions` | CustomVoice 1.7B and VoiceDesign synthesis | `Very happy.`, `用特别愤怒的语气说`, `Speak in an incredulous tone, with a hint of panic.` |
| `--instructions` | `design` | Long-form voice design text: age, gender, timbre, accent/dialect, emotion, speaking style, scene. |
| `--language` | All generation modes | `Auto`, `Chinese`, `English`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`. |
| `--reference-audio` / `--reference-text-file` | Base clone | Use a short reference clip and transcript for voice cloning. |
| `--x-vector-only` | Base clone | Uses speaker embedding only; transcript is optional but quality may be lower. |
| `--inference-arg KEY=VALUE` | All generation modes | Forward Hugging Face generation kwargs such as `max_new_tokens=2048`, `top_p=0.8`, `temperature=0.7`. |
| `--dtype` / `--attn-implementation` | Model loading | CUDA automatically uses `flash_attention_2` when `flash-attn` is installed; pass another backend such as `eager` to override. |

When launched through the main ModoForge TTS server, CustomVoice synthesis also
supports native list batching via `--tts-server-batch-size <N>`. This is an
inference micro-batch limit, not HTTP request concurrency; the server still
serializes model access and writes one output WAV per item.

## CLI reference

### Global

| Flag | Description |
| --- | --- |
| `--version` | Print runtime package version. |
| `--envelope-error` | Emit a structured JSON error envelope on stderr for known runtime errors. |

### `synthesize`

```bash
modoforge-tts-qwen-runtime synthesize \
  --provider qwen \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --device cuda:0 \
  --voice Vivian \
  --text-file /abs/input.txt \
  --output /abs/out.wav
```

| Flag | Required | Description |
| --- | --- | --- |
| `--provider qwen` | yes | Provider id. |
| `--model <id-or-path>` | no | Qwen3-TTS Hugging Face repo id or local model path. |
| `--device <device-map>` | no | `device_map` passed to `Qwen3TTSModel.from_pretrained`; default `cpu`. |
| `--text-file <path>` | yes | Absolute UTF-8 text file path. |
| `--output <path>` | yes | Absolute audio output path. |
| `--voice <speaker-or-id>` | no | CustomVoice speaker; default `Vivian`. If a matching main-repo voice descriptor is active, main repo passes `--voice-file` instead. |
| `--voice-file <path>` | no | Absolute local voice descriptor JSON created by `clone` or `design`. |
| `--instructions <text>` | no | CustomVoice style instruction or VoiceDesign prompt. Required for VoiceDesign synthesis without `--voice-file`. |
| `--language <value>` | no | Language name/hint passed to Qwen3-TTS; default `Auto`. |
| `--reference-audio <path>` | no | Absolute reference audio for Base voice-clone synthesis. |
| `--reference-text-file <path>` | no | Absolute UTF-8 reference transcript for Base voice-clone synthesis. |
| `--x-vector-only` | no | Base clone mode: use speaker embedding only. |
| `--dtype <value>` | no | `auto`, `bfloat16`, `float16`, or `float32`; default `auto`. |
| `--attn-implementation <value>` | no | Attention backend such as `flash_attention_2` or `eager`; defaults to `flash_attention_2` on CUDA when `flash-attn` is installed. |
| `--sample-rate <hz>` | no | Override output sample rate. |
| `--inference-arg KEY=VALUE` | no | Repeatable extra keyword argument for Qwen3-TTS generation. Values are JSON-decoded when possible. |

### `clone`

Creates a reusable local voice descriptor from a reference audio using a Qwen3-TTS Base model.

```bash
modoforge-tts-qwen-runtime clone \
  --provider qwen \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --device cuda:0 \
  --reference-audio /abs/reference.wav \
  --reference-text-file /abs/reference.txt \
  --preferred-name speaker-a \
  --language Chinese \
  --voice-out /abs/speaker-a.json
```

| Flag | Required | Description |
| --- | --- | --- |
| `--provider qwen` | yes | Provider id. |
| `--model <id-or-path>` | no | Qwen3-TTS Base model; default `Qwen/Qwen3-TTS-12Hz-0.6B-Base`. |
| `--device <device-map>` | no | Device map; default `cpu`. |
| `--target-model <id-or-path>` | no | Backward-compatible alias that overrides `--model`. |
| `--reference-audio <path>` | yes | Absolute reference audio path. |
| `--audio-file <path>` | no | Deprecated alias for `--reference-audio`. |
| `--reference-text-file <path>` | no | Absolute reference transcript path. |
| `--x-vector-only` | no | Create an x-vector-only prompt. |
| `--preferred-name <name>` | no | Preferred local voice name. |
| `--language <lang>` | no | Enrollment language hint. |
| `--voice-out <path>` | yes | Absolute JSON descriptor output path. |

### `design`

Creates a local instruction voice descriptor.

```bash
modoforge-tts-qwen-runtime design \
  --provider qwen \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign \
  --device cuda:0 \
  --instructions "warm young female voice" \
  --artifact-dir /abs/designed
```

| Flag | Required | Description |
| --- | --- | --- |
| `--provider qwen` | yes | Provider id. |
| `--model <id-or-path>` | no | Qwen3-TTS VoiceDesign or CustomVoice model; default `Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign`. |
| `--device <device-map>` | no | Device map; default `cpu`. |
| `--instructions <text>` | yes | Inline UTF-8 text describing the desired voice. |
| `--voice <speaker>` | no | CustomVoice speaker id; only valid for CustomVoice models. |
| `--language <lang>` | no | Voice-design language; default `Auto`. |
| `--artifact-dir <path>` | yes | Absolute directory for command artifacts. |

### Voices

Voice commands operate on local descriptor JSON files.

```bash
modoforge-tts-qwen-runtime voices list --provider qwen --kind clone
modoforge-tts-qwen-runtime voices list --provider qwen --kind design --voices-dir /abs/voices
modoforge-tts-qwen-runtime voices delete --provider qwen --voice speaker-a --voices-dir /abs/voices
```

| Flag | Description |
| --- | --- |
| `--kind clone` | List clone descriptors. |
| `--kind design` | List design descriptors. |
| `--kind all` | List all descriptors; default. |
| `--voices-dir <path>` | Descriptor directory; default `$MODOFORGE_MODELS_DIR/tts_qwen/voices`. |
| `--voice <name-or-path>` | Voice name, descriptor stem, or absolute descriptor path for delete. |

### Inspection and model management

```bash
modoforge-tts-qwen-runtime providers list
modoforge-tts-qwen-runtime doctor
modoforge-tts-qwen-runtime models pull --provider qwen --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
modoforge-tts-qwen-runtime models pull --provider qwen --model Qwen/Qwen3-TTS-12Hz-0.6B-Base
modoforge-tts-qwen-runtime models prefetch
modoforge-tts-qwen-runtime models prefetch --all
```

`models pull` and `models prefetch` use Hugging Face `snapshot_download` and store weights under `$MODOFORGE_MODELS_DIR/tts_qwen/<repo-id-with-slashes-replaced>`.
