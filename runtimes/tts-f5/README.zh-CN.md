# tts-f5 runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 [F5-TTS](https://github.com/SWivid/F5-TTS) runtime。它把上游 `f5_tts.api.F5TTS`（`>=1.1,<2`）封装到 ModoForge 的 TTS runtime CLI 契约之后，因此宿主可以像驱动其他 `tts-*` runtime 一样，通过本地 CLI 或 Docker 使用 F5-TTS。

## Profiles

| Profile | 后端 |
| ------- | ---- |
| `cpu`   | CPU torch |
| `cuda`  | CUDA torch（`--cuda <tag>`） |

```bash
runtimes/tts-f5/scripts/install/install.sh cpu
runtimes/tts-f5/scripts/install/install.sh cuda --cuda cu124
```

`[f5]` extra 会安装 `f5-tts>=1.1.21,<2`，并随之引入重型依赖：`torch`、`torchaudio`、`transformers`、`vocos`、`librosa`、`hydra-core`、`torchdiffeq`、`cached_path`、`ema_pytorch`、`x_transformers` 等。

## Provider and models

Provider: `f5-tts`。

### 支持的模型

| Model | 状态 | 说明 |
| ----- | ---- | ---- |
| `F5TTS_v1_Base` | supported | 默认模型；跨语言 zero-shot 克隆效果最好。 |
| `F5TTS_Base` | supported | 旧版 v0 base（vocos / bigvgan）。 |
| `E2TTS_Base` | supported | E2-TTS 变体。 |

自定义微调权重可通过 `--ckpt-file` / `--vocab-file` 加载，详见后文“CLI reference”。

## Provider/model capability matrix

| Model | 声音预设 | 情绪/风格预设 | 语言/时长预设 | Runtime 参数 |
| ----- | -------- | -------------- | -------------- | ------------ |
| `F5TTS_v1_Base` | 无内置固定声音列表。需要 zero-shot `--reference-audio` + `--reference-text-file`；`clone` 会保存可复用 JSON descriptor。 | 无命名情绪枚举；F5 不暴露情绪控制接口。风格来自参考音频和转录文本。 | 支持跨语言克隆。`--language` 会写入 descriptor，但不会转发给上游推理。可用 `--fix-duration` 固定生成时长。 | 加载：`--ckpt-file`、`--vocab-file`、`--ode-method`、`--use-ema/--no-use-ema`、`--vocoder-local-path`、`--hf-cache-dir`。推理：`--speed`、`--nfe-step`、`--cfg-strength`、`--sway-sampling-coef`、`--cross-fade-duration`、`--target-rms`、`--fix-duration`、`--remove-silence/--no-remove-silence`、`--seed`、`--sample-rate`。 |
| `F5TTS_Base` | 同样使用 zero-shot 参考音频。 | 同上：无情绪枚举，风格跟随参考音频。 | 同样支持时长控制；跨语言能力弱于 v1。 | 同样的加载和推理参数。 |
| `E2TTS_Base` | 同样使用 zero-shot 参考音频。 | 同上：无情绪枚举，风格跟随参考音频。 | 同样支持时长控制。 | 同样的加载和推理参数。 |

## Voice, style and cloning

F5-TTS 是 **flow-matching zero-shot voice cloning** 模型。宿主不需要训练：提供一段短参考音频及其转录，模型即可用该音色朗读新文本。

| 能力 | 支持 | 使用方式 |
| ---- | :--: | -------- |
| Zero-shot voice cloning | ✅ | `clone` 注册 voice descriptor；`synthesize` 使用该 descriptor。 |
| 跨语言克隆 | ✅¹ | `F5TTS_v1_Base` 效果最佳。 |
| Reference-conditioned TTS | ✅ | 直接传 `--reference-audio` + `--reference-text-file`。 |
| 单宿主多声音 | ✅ | 每个声音一个 JSON descriptor，由编排层保存。 |
| 文本式声音设计 | ❌ | F5-TTS 必须有参考音频。 |
| 说话人微调 | ⚠️ | 上游支持 `f5-tts_finetune-cli`，此 runtime 不暴露训练；可通过 `--ckpt-file` 加载微调权重。 |
| 情绪 / 风格 tag | ❌ | F5-TTS 不建模情绪标签。 |
| 语速控制 | ✅ | `--speed`。 |
| 时长锁定 | ✅ | `--fix-duration <seconds>`。 |
| 可复现性 | ✅ | `--seed`。 |

¹ 参考音频语言可不同于 `gen_text`；v1 base 训练目标是跟随目标脚本。

### 参考音频建议

- 5–15 秒干净单人语音，mono、24 kHz 最佳（其他采样率会在内部重采样）。
- `--reference-text-file` 应提供参考音频的准确转录。
- 避免强背景音乐和混响；模型会复制参考音频中的这些特征。

### 克隆流程

1. **注册声音**：将参考音频与转录冻结成 JSON descriptor，宿主通常保存在 `<MODOFORGE_HOME>/voices/f5-tts/`：

   ```bash
   modoforge-tts-f5-runtime clone \
     --provider f5-tts \
     --model F5TTS_v1_Base \
     --device cuda \
     --reference-audio /abs/path/voice.wav \
     --reference-text-file /abs/path/voice.txt \
     --voice-out /abs/path/voices/alice.json \
     --language en
   ```

2. **用 descriptor 合成**（宿主通常会执行相同参数）：

   ```bash
   modoforge-tts-f5-runtime synthesize \
     --provider f5-tts \
     --model F5TTS_v1_Base \
     --device cuda \
     --text-file  /abs/path/line.txt \
     --reference-audio /abs/path/voice.wav \
     --reference-text-file /abs/path/voice.txt \
     --output /abs/path/out.wav \
     --speed 1.0 \
     --nfe-step 32 --cfg-strength 2.0 --seed 42
   ```

## CLI reference

### Engine-specific options (`synthesize`)

除通用 `--provider`、`--model`、`--device`、`--text-file`、`--output`、`--reference-audio`、`--reference-text-file`、`--language`、`--sample-rate`、`--speed` 外，`synthesize` 会把下列参数转发给 `f5_tts.api.F5TTS` 构造器和 `F5TTS.infer`。所有参数均可省略；省略时保持上游默认值，确保 runtime 可被宿主无缝替换。

#### 模型加载（`F5TTS(...)`）

| Flag | 类型 | 默认值 | 说明 |
| ---- | ---- | ------ | ---- |
| `--ckpt-file` | path | 自动拉取 | 覆盖 checkpoint（例如微调的 `.safetensors` / `.pt`）。接受绝对路径或 `hf://...` URI。 |
| `--vocab-file` | path | bundled | 自定义 `vocab.txt`。 |
| `--ode-method` | str | `euler` | flow matching 使用的 ODE solver。 |
| `--use-ema/--no-use-ema` | bool | enabled | 开关 EMA 权重。 |
| `--vocoder-local-path` | path | 自动拉取 | 本地 vocos / bigvgan snapshot。 |
| `--hf-cache-dir` | path | HF 默认 | `cached_path` 下载权重时使用的 Hugging Face 缓存目录。 |

#### 推理（`F5TTS.infer(...)`）

| Flag | 类型 | 上游默认 | 说明 |
| ---- | ---- | -------- | ---- |
| `--nfe-step` | int | 32 | denoising step 数量（质量 vs 延迟）。 |
| `--cfg-strength` | float | 2.0 | classifier-free guidance 强度。 |
| `--sway-sampling-coef` | float | -1.0 | sway sampling 系数。 |
| `--cross-fade-duration` | float | 0.15 | 长文本 chunk 之间的交叉淡化时长（秒）。 |
| `--target-rms` | float | 0.1 | 目标响度 RMS。 |
| `--fix-duration` | float | — | 强制生成音频为固定秒数。 |
| `--remove-silence/--no-...` | bool | off | 去除生成 wav 前后静音。 |
| `--seed` | int | random | 复现推理结果的随机种子。 |
| `--speed` | float | 1.0 | 生成速度倍率（通用 flag，也会转发）。 |

调参提示：

- 影响质量最明显的参数：`--nfe-step`（速度可试 16，质量可试 48–64）、`--cfg-strength`（1.5–2.5）、`--seed`（锁定可复现）。
- 长句建议调 `--cross-fade-duration` 平滑 chunk 边界。
- 配音需要固定长度时，优先使用 `--fix-duration`，而不是后处理拉伸。

## Model download and cache

```bash
modoforge-tts-f5-runtime models pull --provider f5-tts --model F5TTS_v1_Base
modoforge-tts-f5-runtime doctor      --provider f5-tts
modoforge-tts-f5-runtime providers list
```

权重会落到 `$MODOFORGE_MODELS_DIR/tts_f5/<model>/`。上游惰性下载通过 `HF_HOME` 固定到 `$MODOFORGE_MODELS_DIR/tts_f5/_cache/huggingface`，本地 CLI 与 Docker 镜像都会复用这套由 Modoforge 控制的缓存。
