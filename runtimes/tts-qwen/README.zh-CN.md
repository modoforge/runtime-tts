# tts-qwen runtime

ModoForge 的本地 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 独立运行时。它通过 CLI 边界封装 Qwen3-TTS 合成、声音克隆、声音设计与模型下载能力，避免主仓库直接导入 `qwen_tts`、PyTorch 和音频栈依赖。

主仓库直连 `qwen` provider 仍然是 DashScope/API 实现；在主 CLI 中使用 `--tts-provider qwen-local` 选择这个本地运行时。

## 工程实践

- **纯 CLI 边界**：主仓库只调用 `modoforge-tts-qwen-runtime`，不导入运行时包或 Qwen3-TTS 依赖。
- **显式参数**：模型 id/路径、设备、音色、参考音频、prompt 文件、输入文本、输出路径和生成参数都通过 CLI flags 传入。
- **依赖隔离**：`qwen-tts`、PyTorch、Transformers 和音频依赖只存在于该运行时 venv/Docker 镜像中。
- **缓存布局**：模型权重、本地 voice prompt 与第三方缓存使用 `$MODOFORGE_MODELS_DIR/tts_qwen`；缓存放在 `$MODOFORGE_MODELS_DIR/tts_qwen/_cache`。
- **本地 profiles**：CPU 与 CUDA 分 profile 安装；CUDA wheel 选择通过 `--cuda <tag>`，与其他 Torch runtime 保持一致。

## Profiles

| Profile | Backend | 使用场景 |
| --- | --- | --- |
| `cpu` | PyTorch CPU / 本地 Qwen3-TTS | 默认便携 profile。 |
| `cuda` | PyTorch CUDA / 本地 Qwen3-TTS | NVIDIA GPU 推理。 |

安装：

```bash
runtimes/tts-qwen/scripts/install.sh cpu
runtimes/tts-qwen/scripts/install.sh cuda --cuda cu124
```

CUDA profile 会在匹配的 PyTorch CUDA wheel 安装完成后，用
`--no-build-isolation` 安装 `flash-attn`。这需要 CUDA toolkit 编译器
`nvcc` 和 C++ 编译器，只有 NVIDIA driver runtime 不够；安装器会尽量从
`nvcc` 自动推导 `CUDA_HOME`，也可以手动设置。如需固定版本，可以覆盖包约束：

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
FLASH_ATTN_PACKAGE='flash-attn==2.8.3' runtimes/tts-qwen/scripts/install.sh cuda --cuda cu124
```

只有明确接受较慢的 manual PyTorch attention 路径时，才设置
`MODOFORGE_TTS_QWEN_SKIP_FLASH_ATTN=1` 跳过安装。

如果 pip 长时间停在 `Building wheel for flash-attn`，说明当前 Python / PyTorch /
CUDA 组合没有匹配的二进制 wheel，正在源码编译。安装器不会设置
`MAX_JOBS` 或 `NVCC_THREADS`；需要控制编译并行度时由你显式设置，或者跳过
`flash-attn` 先快速完成安装。

主 CLI 用法：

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

`--tts-server-batch-size` 控制 runtime server 的原生推理 micro-batch 大小。
对 Qwen3-TTS CustomVoice 请求，server 会把最多 N 条兼容 batch item 合并成一次
上游 `generate_custom_voice()` list 调用（`text` / `language` / `speaker` /
`instruct`）。Base clone、VoiceDesign、voice-file 以及 generation 参数混合的请求会回退到
标量合成路径。

每次 `tts-qwen` 合成请求都会额外写入一份 JSON 审计记录到
`$MODOFORGE_HOME/requests/tts-qwen/YYYY-MM-DD/`。记录包含原始请求、合并后的
`extra_body.modoforge`、每个 item 解析后的参数 bag，以及最终传给 provider 的
kwargs，后期可以逐 item 对比 `voice`、`instructions`、`language`、`temperature`、
`seed` 等音色和生成控制参数。

安装器会在以下目录创建 launcher：

```text
${MODOFORGE_RUNTIMES_DIR:-${MODOFORGE_HOME:-~/.modoforge}/runtimes}/tts-qwen/<profile>/bin
```

## 依赖与框架对齐

该 runtime 跟随当前公开的 Qwen3-TTS PyPI 包：

| 包/框架 | runtime 策略 | 说明 |
| --- | --- | --- |
| `qwen-tts` | `qwen-tts>=0.1.1,<0.2` | 依赖审计时 PyPI 上的最新版本，并限制在下一 minor 版本线之前。 |
| `transformers` | 由 `qwen-tts` 提供 | 上游 `qwen-tts==0.1.1` pin `transformers==4.57.3`。 |
| `accelerate` | 由 `qwen-tts` 提供 | 上游 `qwen-tts==0.1.1` pin `accelerate==1.12.0`。 |
| `torch` / `torchaudio` | 由 profile 预安装 | CPU 使用 PyTorch CPU index；CUDA 使用 `--cuda <tag>` / 对应 PyTorch CUDA index。 |
| `flash-attn` | 仅 CUDA profile | 在 PyTorch 安装后用 `--no-build-isolation` 安装；需要 CUDA toolkit / `nvcc` 和 C++ 编译器；合成时配合 `--attn-implementation flash_attention_2` 使用更快 attention 路径。 |
| 音频/运行时依赖 | 由 `qwen-tts` 与系统包提供 | `soundfile`、`librosa`、`sox`、`onnxruntime`、`einops`；Docker 镜像额外安装 `ffmpeg`、`libsndfile1`、`sox`、`libsox-fmt-all`。 |

## Docker 镜像

Docker 用法与其他本地 TTS runtime 保持一致：镜像 tag 与本地安装 profile 同名。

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

## 环境变量

本地 launcher 设置当前 runtime 和模型根目录，Python runtime 再设置 cache 变量。`MODOFORGE_RUNTIMES_DIR` 仅供应用与安装脚本定位安装项，不会传给 runtime：

| 变量 | 用途 |
| --- | --- |
| `MODOFORGE_HOME` | ModoForge home；Docker 默认 `/models`。 |
| `MODOFORGE_MODELS_DIR` | 共享模型/cache 根目录。 |
| `MODOFORGE_TTS_QWEN_HOME` | 当前 `tts-qwen` runtime 目录。 |
| `XDG_CACHE_HOME` | `$MODOFORGE_MODELS_DIR/tts_qwen/_cache` 下的 cache。 |
| `TORCH_HOME` | `$MODOFORGE_MODELS_DIR/tts_qwen/_cache/torch` 下的 Torch cache。 |
| `HF_HOME` | `$MODOFORGE_MODELS_DIR/tts_qwen/_cache/huggingface` 下的 Hugging Face 根目录。 |
| `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` | runtime 专属 Hugging Face Hub cache。 |
| `MODOFORGE_TTS_REQUEST_AUDIT` | 请求审计开关。默认启用；设置为 `0`、`false`、`no` 或 `off` 可关闭 JSON 写入。 |

## 模型

| Model | 模式 | 说明 |
| --- | --- | --- |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | CustomVoice | 默认合成模型；使用 `--voice` 选择预设 speaker。 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | CustomVoice | 更大的 CustomVoice 模型；上游文档说明支持自然语言 instruction 控制。 |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | Base clone | 默认声音克隆模型；使用 `--reference-audio` 或 `--voice-file`。 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Base clone | 更大的 Base 模型。 |
| `Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign` | VoiceDesign | 默认声音设计模型；使用 `--instructions` 或 `design`。 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | VoiceDesign | 更大的 VoiceDesign 模型。 |

默认模型：`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`。
默认 CustomVoice speaker：`Vivian`。

## Provider/model 能力矩阵

Qwen3-TTS 支持 Chinese、English、Japanese、Korean、German、French、Russian、Portuguese、Spanish、Italian。可用 `Auto` 自动适配语言；已知语言时建议通过 `--language` 显式传入。

| 模型族 | speaker 来源 | 风格/情绪控制 | 可复用 voice descriptor | runtime 命令 |
| --- | --- | --- | --- | --- |
| CustomVoice 0.6B | 9 个预设 speaker | 固定 speaker 音色；文本语义仍会影响韵律。 | 否 | `synthesize --voice <speaker>` |
| CustomVoice 1.7B | 9 个预设 speaker | 自然语言 `--instructions` / 上游 `instruct`，例如 `Very happy.` 或 `用特别愤怒的语气说`。 | 否 | `synthesize --voice <speaker> --instructions <text>` |
| Base 0.6B / 1.7B | 参考音频 | 参考音频 + 转写文本；`--x-vector-only` 可不传转写但质量可能下降。 | 是，通过 `clone` 与 `--voice-file`。 | `clone` 后 `synthesize --voice-file <json>` |
| VoiceDesign 0.6B / 1.7B | 自然语言音色描述 | 通过内联 `--instructions` 字符串描述音色、年龄、性别、口音、韵律、情绪和场景。 | 是，通过 `design` 与 `--voice-file`。 | `design` 后 `synthesize --voice-file <voice.pt>` |

## 预设 speaker 与控制参数

CustomVoice 模型当前上游公开 9 个预设 speaker：

| Speaker | 音色描述 | 原生语言 |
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

Qwen3-TTS 本地 Python API 没有固定 emotion enum。情绪、语速、韵律、口音与表演方向通过自然语言和 generation kwargs 控制：

| 参数 | 适用范围 | 示例/说明 |
| --- | --- | --- |
| `--voice` | CustomVoice | 上表中的预设 speaker。 |
| `--instructions` | CustomVoice 1.7B 与 VoiceDesign 合成 | `Very happy.`、`用特别愤怒的语气说`、`Speak in an incredulous tone, with a hint of panic.` |
| `--instructions` | `design` | 长文本音色设计：年龄、性别、音色、口音/方言、情绪、说话风格、场景。 |
| `--language` | 全部生成模式 | `Auto`、`Chinese`、`English`、`Japanese`、`Korean`、`German`、`French`、`Russian`、`Portuguese`、`Spanish`、`Italian`。 |
| `--reference-audio` / `--reference-text-file` | Base clone | 使用短参考音频和转写文本做声音克隆。 |
| `--x-vector-only` | Base clone | 仅使用 speaker embedding；转写文本可选，但质量可能下降。 |
| `--inference-arg KEY=VALUE` | 全部生成模式 | 转发 Hugging Face generation kwargs，例如 `max_new_tokens=2048`、`top_p=0.8`、`temperature=0.7`。 |
| `--dtype` / `--attn-implementation` | 模型加载 | CUDA 且已安装 `flash-attn` 时会自动使用 `flash_attention_2`；传 `eager` 等其他 backend 可覆盖。 |

通过主仓 ModoForge TTS server 启动时，CustomVoice 合成还支持
`--tts-server-batch-size <N>` 原生 list batching。它是推理 micro-batch 上限，
不是 HTTP 请求并发数；server 仍会串行访问模型，并为每个 item 写出一个 WAV。

## CLI reference

### Global

| Flag | 说明 |
| --- | --- |
| `--version` | 输出运行时包版本。 |
| `--envelope-error` | 已知运行时错误在 stderr 输出结构化 JSON 错误信封。 |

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

| Flag | 必填 | 说明 |
| --- | --- | --- |
| `--provider qwen` | 是 | Provider id。 |
| `--model <id-or-path>` | 否 | Qwen3-TTS Hugging Face repo id 或本地模型路径。 |
| `--device <device-map>` | 否 | 传给 `Qwen3TTSModel.from_pretrained` 的 `device_map`；默认 `cpu`。 |
| `--text-file <path>` | 是 | UTF-8 输入文本绝对路径。 |
| `--output <path>` | 是 | 音频输出绝对路径。 |
| `--voice <speaker-or-id>` | 否 | CustomVoice speaker；默认 `Vivian`。如果主仓当前音色命中本地 descriptor，会改传 `--voice-file`。 |
| `--voice-file <path>` | 否 | `clone` 或 `design` 创建的本地 voice descriptor JSON 绝对路径。 |
| `--instructions <text>` | 否 | CustomVoice 风格指令或 VoiceDesign prompt。没有 `--voice-file` 时，VoiceDesign 模型需要该参数。 |
| `--language <value>` | 否 | 传给 Qwen3-TTS 的语言名称/提示；默认 `Auto`。 |
| `--reference-audio <path>` | 否 | Base voice-clone 合成用参考音频绝对路径。 |
| `--reference-text-file <path>` | 否 | Base voice-clone 合成用参考转写文本绝对路径。 |
| `--x-vector-only` | 否 | Base clone 模式：仅使用 speaker embedding。 |
| `--dtype <value>` | 否 | `auto`、`bfloat16`、`float16` 或 `float32`；默认 `auto`。 |
| `--attn-implementation <value>` | 否 | Attention backend，例如 `flash_attention_2` 或 `eager`；CUDA 且已安装 `flash-attn` 时默认 `flash_attention_2`。 |
| `--sample-rate <hz>` | 否 | 覆盖输出采样率。 |
| `--inference-arg KEY=VALUE` | 否 | 可重复的 Qwen3-TTS generation 额外关键字参数；value 会尽量按 JSON 解析。 |

### `clone`

使用 Qwen3-TTS Base 模型从参考音频创建可复用本地 voice descriptor。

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

| Flag | 必填 | 说明 |
| --- | --- | --- |
| `--provider qwen` | 是 | Provider id。 |
| `--model <id-or-path>` | 否 | Qwen3-TTS Base 模型；默认 `Qwen/Qwen3-TTS-12Hz-0.6B-Base`。 |
| `--device <device-map>` | 否 | 设备映射；默认 `cpu`。 |
| `--target-model <id-or-path>` | 否 | 向后兼容别名，会覆盖 `--model`。 |
| `--reference-audio <path>` | 是 | 参考音频绝对路径。 |
| `--audio-file <path>` | 否 | `--reference-audio` 的废弃别名。 |
| `--reference-text-file <path>` | 否 | 参考转写文本绝对路径。 |
| `--x-vector-only` | 否 | 创建 x-vector-only prompt。 |
| `--preferred-name <name>` | 否 | 本地音色名称偏好。 |
| `--language <lang>` | 否 | 注册语言提示。 |
| `--voice-out <path>` | 是 | JSON descriptor 输出绝对路径。 |

### `design`

创建本地 instruction voice descriptor。

```bash
modoforge-tts-qwen-runtime design \
  --provider qwen \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign \
  --device cuda:0 \
  --instructions "温暖的年轻女声" \
  --artifact-dir /abs/designed
```

| Flag | 必填 | 说明 |
| --- | --- | --- |
| `--provider qwen` | 是 | Provider id。 |
| `--model <id-or-path>` | 否 | Qwen3-TTS VoiceDesign 或 CustomVoice 模型；默认 `Qwen/Qwen3-TTS-12Hz-0.6B-VoiceDesign`。 |
| `--device <device-map>` | 否 | 设备映射；默认 `cpu`。 |
| `--instructions <text>` | 是 | 描述目标音色的内联 UTF-8 字符串。 |
| `--voice <speaker>` | 否 | CustomVoice speaker id；仅对 CustomVoice 模型有效。 |
| `--language <lang>` | 否 | 声音设计语言；默认 `Auto`。 |
| `--artifact-dir <path>` | 是 | 命令 artifact 输出绝对目录。 |

### Voices

Voice 命令操作本地 descriptor JSON 文件。

```bash
modoforge-tts-qwen-runtime voices list --provider qwen --kind clone
modoforge-tts-qwen-runtime voices list --provider qwen --kind design --voices-dir /abs/voices
modoforge-tts-qwen-runtime voices delete --provider qwen --voice speaker-a --voices-dir /abs/voices
```

| Flag | 说明 |
| --- | --- |
| `--kind clone` | 列出 clone descriptor。 |
| `--kind design` | 列出 design descriptor。 |
| `--kind all` | 列出全部 descriptor；默认。 |
| `--voices-dir <path>` | Descriptor 目录；默认 `$MODOFORGE_MODELS_DIR/tts_qwen/voices`。 |
| `--voice <name-or-path>` | delete 使用的音色名、descriptor 文件名 stem 或 descriptor 绝对路径。 |

### 检查与模型管理

```bash
modoforge-tts-qwen-runtime providers list
modoforge-tts-qwen-runtime doctor
modoforge-tts-qwen-runtime models pull --provider qwen --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
modoforge-tts-qwen-runtime models pull --provider qwen --model Qwen/Qwen3-TTS-12Hz-0.6B-Base
modoforge-tts-qwen-runtime models prefetch
modoforge-tts-qwen-runtime models prefetch --all
```

`models pull` 和 `models prefetch` 使用 Hugging Face `snapshot_download`，权重会存放在 `$MODOFORGE_MODELS_DIR/tts_qwen/<repo-id-with-slashes-replaced>`。
