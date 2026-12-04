# tts-voxcpm runtime

ModoForge 的本地 [VoxCPM](https://github.com/openbmb/voxcpm) 独立运行时。它通过 CLI/server 边界封装 VoxCPM 合成、参考音频克隆、指令音色设计、manifest 与模型预取能力，避免主仓直接导入 `voxcpm`、PyTorch 和音频栈依赖。

主 CLI 中使用 provider name `voxcpm`。

## Profiles

| Profile | Backend | 使用场景 |
| --- | --- | --- |
| `cpu` | PyTorch CPU | 默认便携 profile。 |
| `cuda` | PyTorch CUDA | NVIDIA GPU 推理。 |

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

## 依赖

运行时从 PyPI 安装 VoxCPM，并先安装 profile 对应的 PyTorch wheel，确保 CPU/CUDA profile 解析到预期的 torch 包。

| 包 | 策略 |
| --- | --- |
| `voxcpm` | `voxcpm>=2.0.3,<3` |
| `torch` / `torchaudio` | `>=2.5`，从 CPU 或 CUDA PyTorch index 安装 |
| `soundfile` | 运行时直接依赖，用于写音频 |

系统镜像还会安装 `ffmpeg`、`libsndfile1`、`sox` 和 `libsox-fmt-all`。

## 模型

| Model | 说明 |
| --- | --- |
| `openbmb/VoxCPM2` | 默认推荐模型。VoxCPM2 输出 48 kHz 音频。 |
| `openbmb/VoxCPM1.5` | 较早的上游模型族。 |
| `openbmb/VoxCPM-0.5B` | 兼容用 legacy checkpoint 条目。 |

默认模型：`openbmb/VoxCPM2`。

该 runtime 不暴露固定预设音色名。需要音色克隆时传参考音频；需要音色/风格设计时传自然语言 `--instructions`。

## Cache Layout

本地 launcher 与 Docker 镜像使用 per-runtime domain cache：

| 变量 | 路径形状 |
| --- | --- |
| `MODOFORGE_MODELS_DIR` | 模型/cache 根目录 |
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

参考音频克隆：

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --input "A cloned voice line" \
  --output /abs/out.wav \
  --reference-audio /abs/reference.wav
```

高保真 prompt 克隆：

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --input "Continue in the same voice" \
  --output /abs/out.wav \
  --prompt-audio /abs/prompt.wav \
  --prompt-text "Exact transcript of the prompt audio"
```

指令音色/风格控制：

```bash
modoforge-tts-voxcpm-runtime synthesize \
  --provider voxcpm \
  --input "Welcome to the story" \
  --output /abs/out.wav \
  --instructions "A calm middle-aged narrator with a warm tone"
```

关键 flags：

| Flag | 说明 |
| --- | --- |
| `--provider voxcpm` | Provider id。 |
| `--model <id-or-path>` | VoxCPM 模型 id 或本地路径；默认 `openbmb/VoxCPM2`。 |
| `--device <device>` | 传给 `VoxCPM.from_pretrained`；默认 `cpu`。 |
| `--input <text>` | 要合成的文本。 |
| `--output <path>` | 绝对音频输出路径。 |
| `--instructions <text>` | 自然语言音色/风格指令，会以 `(instructions)` 形式拼到文本前。 |
| `--reference-audio <path>` | 可控克隆参考音频。 |
| `--reference-text <text>` | 参考转写；未传 prompt text 时也作为 prompt text 使用。 |
| `--prompt-audio <path>` / `--prompt-text <text>` | continuation/高保真克隆用 prompt 音频和精确转写。 |
| `--cfg-value <float>` | Guidance scale，默认 `2.0`。 |
| `--inference-timesteps <int>` | Diffusion steps，默认 `10`。 |
| `--normalize` / `--no-normalize` | 文本 normalize 开关；默认关闭。 |
| `--denoise` / `--no-denoise` | 去噪开关；默认关闭。 |
| `--retry-badcase` / `--no-retry-badcase` | 异常生成重试；默认开启。 |
| `--optimize` / `--no-optimize` | 加载期优化；默认开启。 |
| `--load-denoiser` / `--no-load-denoiser` | 加载可选 denoiser；默认关闭。 |
| `--extra-inference-args KEY=VALUE` | 可重复，额外转发给 `VoxCPM.generate` 的 kwargs。 |

### Clone

`clone` 创建可复用 reference descriptor。它会把参考音频复制到 artifact directory，并在 stdout 输出 JSON。

```bash
modoforge-tts-voxcpm-runtime clone \
  --provider voxcpm \
  --reference-audio /abs/reference.wav \
  --reference-text "Reference transcript" \
  --artifact-dir /abs/voice-artifacts
```

Descriptor mode：`reference-zero-shot`。

### Design

`design` 为上层创建无状态 instruction descriptor。

```bash
modoforge-tts-voxcpm-runtime design \
  --provider voxcpm \
  --instructions "A cheerful young narrator with clear diction" \
  --artifact-dir /abs/voice-artifacts
```

Descriptor mode：`instruction-zero-shot`。

### Manifest 和 Models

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
