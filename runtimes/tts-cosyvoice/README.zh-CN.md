# tts-cosyvoice runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 CosyVoice TTS runtime。runtime 有意与主代码库隔离，只通过显式 CLI 契约被宿主消费。

## 工程实践

- 纯 CLI 边界；宿主与 runtime 之间无 RPC、无 HTTP、无 JSON 协议。
- 所有运行参数均通过显式 flag 传入，便于复现、审计和生成错误信封。
- 重型 ML 依赖（`torch`、`transformers`、`modelscope`、`diffusers` 等）只存在于该包中，不泄漏到调用方环境。
- 宿主专用 venv 与 Docker image 是等价交付形式，都由同一 runtime package 构建。
- 模型权重统一放在共享 `$MODOFORGE_MODELS_DIR/tts_cosyvoice/` 资产根；与 venv 强绑定的上游源码 checkout 放在当前 install 的 `third_party/` 目录。
- 使用当前上游 CosyVoice `AutoModel` 入口和推理依赖集合。硬件变体通过独立 venv profile 管理，而不是通过 extras 管理。

## Profiles

| Profile | Backend |
| ------- | ------- |
| `cpu` | CPU torch。 |
| `cuda` | 通过 `--cuda <tag>` 选择 CUDA torch wheel。 |
| `apple-silicon` | macOS arm64 torch / MPS。 |
| `deepspeed` | 通过 `--cuda <tag>` 选择 CUDA torch wheel，并安装 DeepSpeed extra（Linux）。 |

Install:

```bash
runtimes/tts-cosyvoice/scripts/install/install.sh cpu
runtimes/tts-cosyvoice/scripts/install/install.sh cuda --cuda cu121
runtimes/tts-cosyvoice/scripts/install/install.sh apple-silicon
runtimes/tts-cosyvoice/scripts/install/install.sh deepspeed --cuda cu121
```

每个 profile 位于 `~/.modoforge/runtimes/tts-cosyvoice/<profile>/.venv`，彼此独立。新增 profile 不会修改已有 profile；所有 profile 暴露同一套 CLI 契约。

`--cuda` 与其他 torch-based `tts-*` runtime 保持一致：先按 CUDA tag 选择 PyTorch wheel index，再安装 runtime extra。由于 CosyVoice 当前 pin `torch==2.3.1` / `torchaudio==2.3.1`，默认 CUDA tag 为 `cu121`。

在 Linux x86-64 上，`cu121` 同时选择 Microsoft 发布的 ONNX Runtime 1.18.0 CUDA 12 wheel。`cu118` 使用 PyPI 上的 CUDA 11 wheel。

## Provider and models

| Provider | Kind | Extras | 说明 |
| -------- | ---- | ------ | ---- |
| `cosyvoice` | TTS | `[cosyvoice]` | SFT、zero-shot clone、cross-lingual、instruct2。 |

支持的模型标识：

| Provider | Supported models |
| -------- | ---------------- |
| `cosyvoice` | `iic/CosyVoice2-0.5B`, `iic/CosyVoice-300M-SFT`, `iic/CosyVoice-300M`, `iic/CosyVoice-300M-Instruct`, `FunAudioLLM/CosyVoice2-0.5B`, `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` |

`cosyvoice` 是 ModoForge provider id；实现本身会感知模型家族，并使用 CosyVoice 上游 `AutoModel` selector。CosyVoice 1（`cosyvoice.yaml`）、CosyVoice 2（`cosyvoice2.yaml`）和 Fun-CosyVoice 3（`cosyvoice3.yaml`）checkpoint 都能在不改变 runtime 契约的情况下正确分发。

## Provider/model capability matrix

| Model | 声音预设 / 声音来源 | 情绪/风格预设 | 语言 / 模式预设 | Runtime 参数 |
| ----- | ------------------- | -------------- | ---------------- | ------------ |
| `iic/CosyVoice2-0.5B` | 官方 ModelScope tree 不包含 `spk2info.pt`，因此 base checkpoint 无固定内置 SFT voice list。可使用 `--reference-audio` + `--reference-text-file` 做 zero-shot prompt，使用 `--zero-shot-spk-id` 复用持久 prompt，或使用 `clone` 生成 portable descriptor。 | 无固定 emotion enum。自由风格由 `--mode instruct2` + `--instructions` + `--reference-audio` 控制。 | `--mode auto|zero-shot|cross-lingual|instruct2`；仅当存在兼容 checkpoint / 用户注册 speaker table 时支持 `sft`。语言 hint 如 `zh`、`en`、`ja`、`ko`、`yue`。 | `--sample-rate`、`--stream`、`--speed`、`--text-frontend/--no-text-frontend`、`--prompt-cache-dir`、`--load-jit`、`--load-trt`、`--load-vllm`、`--fp16/--no-fp16`、`--trt-concurrent`、`--inference-arg`。 |
| `FunAudioLLM/CosyVoice2-0.5B` | 官方 Hugging Face tree 不包含 `spk2info.pt`，无固定内置 SFT voice ids。zero-shot / 持久 speaker / descriptor surface 同上。 | 同样支持自由 `instruct2` 控制；无命名 emotion enum。 | `auto`、`zero-shot`、`cross-lingual`、`instruct2`；仅在存在兼容 speaker table 时支持 `sft`。 | 同上。 |
| `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | 官方 ModelScope 与 Hugging Face tree 都不包含 `spk2info.pt`，无固定内置 SFT voice ids。zero-shot / 持久 speaker / descriptor surface 同上。 | 同样支持自由 `instruct2` 控制；无命名 emotion enum。 | `auto`、`zero-shot`、`cross-lingual`、`instruct2`；仅在存在兼容 speaker table 时支持 `sft`。 | 同上。 |
| `iic/CosyVoice-300M-SFT` | 官方 ModelScope `spk2info.pt` 内置七个 SFT voice id：`中文女`、`中文男`、`日语男`、`粤语女`、`英文女`、`英文男`、`韩语女`。使用 `--voice` 选择，或用 `voices list` 查看。 | 无自由 instruction path；无 emotion preset enum。 | `--mode sft`（或 `auto` + `--voice`）。 | `--sample-rate`、`--stream`、`--speed`、`--text-frontend/--no-text-frontend`、engine / inference pass-through。 |
| `iic/CosyVoice-300M` | Zero-shot prompt、cross-lingual prompt、持久 `--zero-shot-spk-id`，以及 `voice-convert` 音色参考。 | 无固定 emotion enum；风格跟随 prompt / reference audio。 | `auto`、`zero-shot`、`cross-lingual`；`voice-convert` 用于音色迁移。 | `--stream`、`--speed`、`--text-frontend`、`--load-jit`、`--load-trt`、`--load-vllm`、`--fp16`、`--trt-concurrent`、`--inference-arg`。 |
| `iic/CosyVoice-300M-Instruct` | 官方 ModelScope `spk2info.pt` 内置同样七个 SFT voice id：`中文女`、`中文男`、`日语男`、`粤语女`、`英文女`、`英文男`、`韩语女`。CosyVoice 1 instruct 模式不需要 reference audio。 | 通过 `--mode instruct` + `--instructions` + `--voice` 做自由风格/情绪 instruction。 | `auto`、`sft`、`instruct`；语言 hint 如 `zh`、`en`、`ja`。 | 同通用 CosyVoice flags 与 pass-through kwargs。 |

官方 voice-source 检查，最后验证于 2026-05-03：

- `iic/CosyVoice-300M-SFT` 和 `iic/CosyVoice-300M-Instruct`：已从 ModelScope 下载 `spk2info.pt` 并解析 speaker-table keys；完整 preset list 为 `中文女`、`中文男`、`日语男`、`粤语女`、`英文女`、`英文男`、`韩语女`。
- `iic/CosyVoice2-0.5B`、`FunAudioLLM/CosyVoice2-0.5B`、`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`：已检查 ModelScope / Hugging Face 官方 repository tree，不包含 `spk2info.pt`；因此官方 release assets 中无固定内置 SFT voice ids。

对任何自定义或未来 checkpoint，权威 runtime 命令仍是模型拉取后运行：`voices list --provider cosyvoice --model <model> --device <device>`。

## Dependencies

[pyproject.toml](pyproject.toml) 中的 `[cosyvoice]` extra 精确 pin 了上游 [`FunAudioLLM/CosyVoice/requirements.txt`](https://github.com/FunAudioLLM/CosyVoice/blob/main/requirements.txt) 的推理子集：`torch==2.3.1`、`torchaudio==2.3.1`、`transformers==4.51.3`、`modelscope==1.20.0`、`HyperPyYAML==1.2.3`、`diffusers==0.29.0`、`lightning==2.2.4`、`onnxruntime==1.18.0`、`wetext==0.0.4`、`x-transformers==2.11.24` 等。上游 server/UI 包（`fastapi`、`gradio`、`uvicorn` 等）有意省略，因为此 runtime 只暴露 CLI。

`pyproject.toml` 固定使用支持标准 PEP 517 隔离构建的 `openai-whisper==20250625`，并声明 `setuptools<81` 以满足 `lightning==2.2.4` 与 `modelscope==1.20.0` 的运行时 `pkg_resources` 依赖，无需在安装 hook 中单独预装。

可选 extras 也跟随上游：

| Extra | 用途 |
| ----- | ---- |
| `cosyvoice` | 必需推理依赖（总是由 `scripts/install/install.sh` 安装）。 |
| `deepspeed` | Linux + CUDA 加速器（`deepspeed==0.15.1`）。 |
| `trt` | TensorRT-LLM 加速（`tensorrt-cu12==10.13.3.9`，Linux）。 |
| `server` | 上游 FastAPI/Gradio demo packages；**此 runtime 不使用**。 |

## Third-party sources

CosyVoice 及其 `Matcha-TTS` 依赖不在 PyPI 上。二者必须 checkout 到 `<install_root>/third_party/`：

```text
<install_root>/third_party/
  CosyVoice/        # https://github.com/FunAudioLLM/CosyVoice (recursive)
  Matcha-TTS/       # https://github.com/shivammehta25/Matcha-TTS
```

若目录缺失，`scripts/install/install.sh` 会自动 clone。GitHub 慢或不通时，可设置 `MODOFORGE_GITHUB_MIRROR` 走镜像，例如：

```bash
MODOFORGE_GITHUB_MIRROR=https://gh-proxy.com/ \
  runtimes/tts-cosyvoice/scripts/install/install.sh cuda --cuda cu121
```

Docker image 会在 build 时 clone 同一组源码。

## Voice, style and cloning

此 runtime 暴露 CosyVoice 的完整 voice cloning 与 customization surface。每项能力都可通过 CLI 选择，无需改代码，并且一一映射到上游 `cosyvoice.cli.cosyvoice` 推理方法。

| 能力 | Mode / 子命令 | 上游方法 | 模型 |
| ---- | ------------- | -------- | ---- |
| SFT preset voices | `synthesize --mode sft` | `inference_sft` | `*-300M-SFT`、`CosyVoice2-0.5B`、`Fun-CosyVoice3` |
| Zero-shot voice cloning | `synthesize --mode zero-shot` | `inference_zero_shot` | 所有 checkpoint |
| Cross-lingual cloning（audio-only） | `synthesize --mode cross-lingual` | `inference_cross_lingual` | 所有 checkpoint |
| Instruct voice design（CosyVoice 1） | `synthesize --mode instruct` | `inference_instruct` | `iic/CosyVoice-300M-Instruct` |
| Instruct voice design（CosyVoice 2/3） | `synthesize --mode instruct2` | `inference_instruct2` | `CosyVoice2-0.5B`、`Fun-CosyVoice3` |
| Voice conversion（timbre transfer） | `voice-convert` | `inference_vc` | `iic/CosyVoice-300M` 及其他 CosyVoice 1 checkpoint |
| 持久 zero-shot speakers | `voices register` | `add_zero_shot_spk` + `save_spkinfo` | 所有 checkpoint |
| 列出内置 SFT speakers | `voices list` | `list_available_spks` | 所有 checkpoint |
| 冻结 portable voice descriptor | `clone` | n/a — JSON sidecar | 所有 checkpoint |

快速 recipe：

- **SFT preset voice**：对 SFT-capable 模型使用 `synthesize --voice <spk_id>`。用 `voices list --model <id>` 发现可用 speaker。
- **Zero-shot cloning**：传 `--reference-audio` 与 `--reference-text-file`（prompt audio 及其精确转录）。`clone` 会把该 pair 冻结为 portable ModoForge voice JSON。
- **Cross-lingual cloning**：传 `--mode cross-lingual` 且只带 `--reference-audio`（无需转录）；适合 prompt 与目标语言不同的场景。
- **Instruct voice design（v2/v3）**：传 `--mode instruct2`、`--instructions`、`--reference-audio`，使用 CosyVoice2/3 的 `inference_instruct2` 路径（例如“speak slowly with a calm tone”）。
- **Instruct voice design（v1）**：对 `*-Instruct` checkpoint 传 `--mode instruct`、`--voice <spk_id>`、`--instructions`。
- **Voice conversion**：使用 `voice-convert --source-audio <src> --reference-audio <ref>` 保留源内容并复制参考音色。需要暴露 `inference_vc` 的 CosyVoice 1 checkpoint。
- **Stable zero-shot speakers**：运行一次 `voices register --reference-audio … --zero-shot-spk-id studio-001`；之后 `synthesize --zero-shot-spk-id studio-001` 可复用注册 prompt，无需重新上传音频。
- **Prompt cache descriptors**：`clone --prompt-cache-dir <dir>` 会在 voice profile 旁物化 `reference.wav`、`reference.txt`、`modoforge_voice_cache.json`。主 ModoForge 进程可携带 opaque voice token，而 runtime 仍接收显式文件路径。

### 多 speaker 示例命令

列出 SFT checkpoint 内置 speaker：

```bash
modoforge-tts-cosyvoice-runtime voices list \
  --provider cosyvoice \
  --model iic/CosyVoice-300M-SFT \
  --device cuda
```

使用内置 SFT speaker 合成：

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

注册并复用稳定 zero-shot speaker：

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

渲染原生 multi-speaker segment batch（不混音）：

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

所有运行输入都必须通过显式 CLI flag 传入。指向用户数据的文件/目录参数必须使用绝对路径；这样本地 venv 与 Docker 执行路径都可复现。

全局 flags：

| Flag | 适用范围 | 说明 |
| ---- | -------- | ---- |
| `--version` | 顶层命令 | 打印 runtime package 版本。 |
| `--envelope-error` | 所有叶子子命令 | 已知错误被捕获时在 stderr 输出结构化 JSON error envelope。 |

### `synthesize` flags

单句合成命令接受的通用 ModoForge TTS flags：

| Flag | 必需 | 说明 |
| ---- | ---- | ---- |
| `--provider cosyvoice` | 是 | Runtime provider id。 |
| `--model <id>` | 是 | CosyVoice checkpoint id，例如 `iic/CosyVoice2-0.5B`。 |
| `--device <device>` | 是 | 传给引擎的执行设备，例如 `cpu`、`cuda`、`cuda:0` 或 `mps`。 |
| `--text-file /abs/text.txt` | 是 | 待合成 UTF-8 文本；空文件会被拒绝。 |
| `--output /abs/out.wav` | 是 | 输出 WAV 路径；provider 会创建父目录。 |
| `--voice <spk_id>` | 取决于 mode | SFT speaker id，或 CosyVoice 1 instruct speaker id。 |
| `--reference-audio /abs/ref.wav` | 取决于 mode | zero-shot、cross-lingual、instruct2 使用的 prompt/reference audio。 |
| `--reference-text-file /abs/ref.txt` | 取决于 mode | `--reference-audio` 的精确转录；zero-shot prompt mode 需要。 |
| `--language <lang>` | 否 | 传给 CosyVoice 的可选语言 hint，例如 `zh`、`en`、`ja`、`ko` 或 `yue`。 |
| `--sample-rate 24000` | 否 | 覆盖输出 WAV sample rate；未传时使用引擎 sample rate。 |
| `--speed 1.0` | 否 | 语速倍率，必须大于 `0`。 |

`synthesize` 接受的 CosyVoice 专属 flags：

| Flag | 默认值 | 转发目标 / 作用 |
| ---- | ------ | --------------- |
| `--mode <mode>` | `auto` | 选择上游 `engine.inference_*` 方法。取值：`auto`、`sft`、`zero-shot`、`cross-lingual`、`instruct`、`instruct2`；`auto` 根据 voice/reference/instruction flags 推导路径。 |
| `--instructions <text>` | — | CosyVoice instruct / instruct2 的自由风格或情绪 instruction；空文件会被拒绝。 |
| `--stream` | off | 开启 CosyVoice streaming generation。 |
| `--text-frontend` / `--no-text-frontend` | on | 开启或关闭 CosyVoice 文本前端归一化。 |
| `--zero-shot-spk-id <id>` | — | 使用或记录稳定 CosyVoice zero-shot speaker id。 |
| `--prompt-cache-dir /abs/cache` | — | cloned descriptor 或 registered speaker 使用的物化 prompt cache 目录。 |
| `--load-jit` | off | checkpoint 支持时请求加载 JIT assets。 |
| `--load-trt` | off | checkpoint 支持时请求加载 TensorRT assets。 |
| `--load-vllm` | off | checkpoint 支持时请求加载 vLLM flow。 |
| `--fp16` / `--no-fp16` | 按 device 推导 | 覆盖半精度推理；不传则由 runtime 根据 `--device` 决定。 |
| `--trt-concurrent N` | `1` | TensorRT 并发请求数，必须大于 `0`。 |
| `--inference-arg KEY=VALUE` | 可重复 | 额外传给选中的 `engine.inference_*` 方法的 kwarg；VALUE 会尽量按 JSON 解析。 |

### `synthesize-segments` flags 与 manifest 字段

`synthesize-segments` 会为每个输入 segment 渲染一个 WAV，并写出结果 manifest；它有意不混音、不 mux 视频。

| Flag | 必需 | 说明 |
| ---- | ---- | ---- |
| `--provider cosyvoice` | 是 | Runtime provider id。 |
| `--model <id>` | 是 | 未在 segment 覆盖 `model` 时使用的默认模型。 |
| `--device <device>` | 是 | 未在 segment 覆盖 `device` 时使用的默认设备。 |
| `--input-json /abs/dialogue.json` | 是 | Segment manifest，必须包含非空 `segments` 数组。 |
| `--output-dir /abs/wavs` | 是 | 逐段 WAV 输出目录。 |
| `--output-json /abs/result.json` | 是 | 结果 manifest 路径。 |

每个 segment 会先继承 manifest 顶层 `defaults` 对象中的 key，再由 segment 对象覆盖。支持字段如下：

| Manifest key | 必需 | 说明 |
| ------------ | ---- | ---- |
| `id` | 否 | 稳定 segment id，用于派生输出文件名。 |
| `text` / `text_file` | 是 | 内联文本或绝对 UTF-8 文本文件路径。 |
| `model` | 否 | 单段 checkpoint 覆盖。 |
| `device` | 否 | 单段 device 覆盖。 |
| `voice` | 取决于 mode | SFT 或 instruct speaker id。 |
| `mode` | 否 | 与 `synthesize --mode` 相同；默认 `auto`。 |
| `instructions` | 取决于 mode | 内联 instruction 文本。 |
| `reference_audio` | 取决于 mode | 绝对 reference audio 路径。 |
| `reference_text` / `reference_text_file` | 取决于 mode | 内联 reference transcript 或绝对文件路径。 |
| `language` | 否 | 可选语言 hint。 |
| `sample_rate` | 否 | 输出 sample-rate 覆盖。 |
| `stream` | 否 | Boolean streaming 开关。 |
| `speed` | 否 | 语速倍率，默认 `1.0`。 |
| `text_frontend` | 否 | Boolean 文本前端开关，默认 `true`。 |
| `zero_shot_spk_id` | 否 | 稳定 zero-shot speaker id。 |
| `prompt_cache_dir` | 否 | 绝对 prompt cache 目录。 |
| `load_jit`, `load_trt`, `load_vllm` | 否 | Boolean accelerator asset 开关。 |
| `fp16` | 否 | Boolean 半精度覆盖；省略时使用 runtime 默认。 |
| `trt_concurrent` | 否 | TensorRT 并发数，默认 `1`。 |
| `inference_args` | 否 | 选中 `engine.inference_*` 的 pass-through 对象。 |

### `clone` flags

`clone` 会把 zero-shot prompt 冻结成 portable ModoForge voice descriptor；它不训练模型。

| Flag | 必需 | 说明 |
| ---- | ---- | ---- |
| `--provider cosyvoice` | 是 | Runtime provider id。 |
| `--model <id>` | 是 | 用来解释 reference prompt 的 checkpoint。 |
| `--device <device>` | 是 | 用于校验/物化的执行设备。 |
| `--reference-audio /abs/ref.wav` | 是 | Reference audio sample。 |
| `--reference-text-file /abs/ref.txt` | 是 | Reference audio 的精确转录。 |
| `--voice-out /abs/voice.json` | 是 | 输出 voice descriptor JSON。 |
| `--language <lang>` | 否 | 存入 descriptor 的可选语言 hint。 |
| `--prompt-cache-dir /abs/cache` | 否 | 在 descriptor 旁物化 `reference.wav`、`reference.txt` 与 cache metadata。 |
| `--zero-shot-spk-id <id>` | 否 | 存入 descriptor 的稳定 CosyVoice speaker id。 |

### `voice-convert` flags

`voice-convert` 映射到 CosyVoice 1 `inference_vc`：保留 source 内容，并复制 reference 音色。

| Flag | 必需 | 说明 |
| ---- | ---- | ---- |
| `--provider cosyvoice` | 是 | Runtime provider id。 |
| `--model <id>` | 是 | 支持 `inference_vc` 的 CosyVoice 1 checkpoint，例如 `iic/CosyVoice-300M`。 |
| `--device <device>` | 是 | 执行设备。 |
| `--source-audio /abs/source.wav` | 是 | 保留语言内容的源音频。 |
| `--reference-audio /abs/ref.wav` | 是 | 被复制音色的参考音频。 |
| `--output /abs/converted.wav` | 是 | 输出 WAV 路径。 |
| `--sample-rate 24000` | 否 | 输出 sample-rate 覆盖。 |
| `--stream` | 否 | 开启 streaming generation。 |
| `--speed 1.0` | 否 | 语速倍率，必须大于 `0`。 |
| `--load-jit`, `--load-trt`, `--load-vllm` | 否 | Accelerator asset 开关。 |
| `--fp16` / `--no-fp16` | 否 | 半精度覆盖。 |
| `--trt-concurrent N` | 否 | TensorRT 并发请求数，必须大于 `0`。 |
| `--inference-arg KEY=VALUE` | 否 | 可重复的 `engine.inference_vc(...)` pass-through。 |

### Inspection 与 model-management flags

| Command | Flags | 说明 |
| ------- | ----- | ---- |
| `voices list` | `--provider`、`--model`、`--device` | 列出 checkpoint 内置的 SFT speaker ids。 |
| `voices register` | `--provider`、`--model`、`--device`、`--reference-audio`、`--reference-text-file`、`--zero-shot-spk-id`、`--save` / `--no-save` | 将稳定 zero-shot speaker 注册到 checkpoint，并可选择持久化 `spk2info.pt`。 |
| `models pull` | `--provider`、`--model` | 下载单个已注册模型。 |
| `models prefetch` | 可选 `--kind`、`--provider`、`--all` | 为选定 provider 下载默认模型，加 `--all` 下载全部支持模型；默认所有 provider。 |
| `providers list` | 无 | 打印 provider metadata、支持模型与 voice capability flags。 |
| `doctor` | 无 | 打印环境、torch、third-party source 与 provider health 诊断。 |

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
  [--language zh|en|ja|ko|yue] \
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
  [--language <lang>] \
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

CosyVoice 专属 flag 会与通用 ModoForge flag 并列暴露，方便调用方在不修改 runtime 契约的前提下使用上游新能力。`--mode auto` 保持旧行为：reference audio + transcript 走 zero-shot；只有 reference audio 走 cross-lingual；instruction + reference audio 走 instruct2；instruction + `--voice` 走 CosyVoice 1 instruct；只有 `--voice` 走 SFT。

### Forward-compatible pass-through flags

两个可重复 escape hatch 可在无需 runtime release 的情况下转发任何上游 kwarg：

- `--inference-arg KEY=VALUE` 原样传给 `--mode` 选择的 `engine.inference_*` 方法，适合新 inference flag，如 `min_token_count=8` 或 `repetition_penalty=1.05`。

每个 VALUE 会优先按 JSON 解析（`true`/`false`/数字/list/object），失败则保留为字符串。两者都可用于 `synthesize` 与 `voice-convert`。

## License notes

CosyVoice 本身为 Apache-2.0，但部分可选依赖有各自许可证；权威清单见上游 `requirements.txt`。克隆真实人物声音需要取得说话人明确授权。
