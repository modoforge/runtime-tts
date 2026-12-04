# tts-indextts runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 IndexTTS / IndexTTS-2 runtime。它将 [bilibili / IndexTTS](https://github.com/index-tts/index-tts) 封装为 CLI 驱动的 TTS provider，并对 **zero-shot voice cloning**、**情绪控制** 与 **时长/间隔控制** 提供一等支持。

## Profiles

| Profile | 后端 |
| ------- | ---- |
| `cpu`   | CPU torch |
| `cuda`  | CUDA torch（`--cuda <tag>`） |

```bash
runtimes/tts-indextts/scripts/install.sh cpu
runtimes/tts-indextts/scripts/install.sh cuda --cuda cu128
```

安装脚本会创建隔离 venv，并直接从上游安装 IndexTTS：`indextts @ git+https://github.com/index-tts/index-tts.git@b5bd6579e3b1`。上游本身 pin 了 `torch==2.8.*` / `transformers==4.52.1`。
该 runtime 需要 Python 3.10 或 3.11，因为上游当前 pin 的 `numba==0.58.1` 会在安装阶段拒绝 Python 3.12+。

## Provider and models

Provider: `indextts`。

### 支持的模型

| Model | Engine | 状态 |
| ----- | ------ | ---- |
| `IndexTeam/IndexTTS` | `indextts.infer.IndexTTS` | supported（legacy） |
| `IndexTeam/IndexTTS-1.5` | `indextts.infer.IndexTTS` | supported |
| `IndexTeam/IndexTTS-2` | `indextts.infer_v2.IndexTTS2` | supported（推荐） |

runtime 会在解析后的模型目录名包含 `indextts-2` / `indextts2`（大小写不敏感）时自动选择 V2 入口；其他模型回退到 V1.5 入口。

```bash
modoforge-tts-indextts-runtime models pull \
    --provider indextts \
    --model IndexTeam/IndexTTS-2 \
    --device cpu
```

## Provider/model capability matrix

| Model | 声音预设 | 情绪/风格预设 | 语言/时长预设 | Runtime 参数 |
| ----- | -------- | -------------- | -------------- | ------------ |
| `IndexTeam/IndexTTS-1.5` | 无固定声音列表。需要 zero-shot `--reference-audio`；`clone` 会保存包含参考音频路径和可选转录的 JSON descriptor。 | V1 引擎无解耦情绪控制。通用 `--emotion` 会被 CLI 接收，但只有在选择 V2 模型时才会映射为 V2 情绪文本。 | 偏中文（manifest 中能力为 `zh`）。 | 初始化：`--fp16`、`--use-cuda-kernel`。推理/生成：`--max-text-tokens-per-segment`、`--top-p`、`--top-k`、`--temperature`、`--length-penalty`、`--num-beams`、`--repetition-penalty`、`--max-mel-tokens`（V1 默认 cap `600`）、`--no-do-sample`、`--verbose`。 |
| `IndexTeam/IndexTTS-2` | 无固定声音列表。需要说话人 prompt `--reference-audio`；`clone` 保存可复用 JSON descriptor。 | V2-only 解耦情绪控制。最多选择一种主情绪来源：`--emo-audio-prompt` + `--emo-alpha`、`--emo-vector`、或 `--use-emo-text` / `--emo-text`；当未指定其他情绪来源时，`--emotion <text>` 等价于文本情绪。情绪向量维度为 `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`，每项在 `[0,1]`。`--use-random` 开启随机情绪采样。 | 偏中文（manifest 中能力为 `zh`）。时长/间隔：`--interval-silence` 毫秒（默认 `200`）、`--max-text-tokens-per-segment`、`--max-mel-tokens`（V2 默认 cap `1500`）。 | 初始化：`--fp16`、`--use-cuda-kernel`、`--use-deepspeed`、`--use-accel`、`--use-torch-compile`。生成：`--top-p`、`--top-k`、`--temperature`、`--length-penalty`、`--num-beams`、`--repetition-penalty`、`--no-do-sample`、`--verbose`。 |
| `IndexTeam/IndexTTS` | 本地存在匹配 snapshot 时使用的 legacy-compatible V1 模型 id。 | 同 V1.5。 | 同 V1.5。 | 同 V1.5。 |

## Voice, style and cloning

IndexTTS 是 **zero-shot** TTS 系统：没有传统 speaker codebook，每次合成都由短参考音频条件化。

- **Speaker voice clone**：在 `synthesize` 中传 `--reference-audio /abs/path/to/spk.wav`。5–15 秒干净单人音频效果最好；更长 prompt 会自动截断到 15 秒。
- **Voice profile freeze**：`clone` 写入 JSON descriptor，将参考音频和转录固定下来，供上游工具作为稳定 “voice id” 复用。

  ```bash
  modoforge-tts-indextts-runtime clone \
      --provider indextts --model IndexTeam/IndexTTS-2 --device cpu \
      --reference-audio /abs/spk.wav \
      --reference-text-file /abs/spk.txt \
      --voice-out /abs/voices/alice.json
  ```

- **Emotion-decoupled cloning（仅 V2）**：IndexTTS-2 将 *speaker timbre* 与 *emotional expression* 分离。你可以保持说话人 prompt 不变，并通过下列方式控制情绪：

  | 控制方式 | CLI flag | 说明 |
  | -------- | -------- | ---- |
  | 情绪参考音频 | `--emo-audio-prompt /abs/emo.wav` + `--emo-alpha 0.0..1.0` | 默认 `emo_alpha=1.0`。 |
  | 8 维向量 | `--emo-vector "h,a,s,af,d,m,sup,c"` | 顺序为 `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`，每项在 `[0,1]`。 |
  | 自由文本 | `--emo-text "你吓死我了！"`（隐含 `--use-emo-text`） | 推荐 `--emo-alpha ~0.6`。 |
  | 随机采样 | `--use-random` | 多样性更高，克隆保真度更低。 |

  audio / vector / text 三种主情绪来源最多选择一种。通用 `--emotion <text>` 是便捷别名：当未选择其他情绪来源时会映射为 `use_emo_text=True` + `emo_text=<text>`。

## CLI reference

`synthesize` 接受标准 ModoForge TTS 参数：`--provider`、`--model`、`--device`、`--text-file`、`--output`、`--reference-audio`、`--reference-text-file`、`--emotion`。除此之外，还包含以下 IndexTTS 专属参数，按 argparse group 组织。

### Engine init（构造器 flags）

| Flag | 转发为 | 适用范围 |
| ---- | ------ | -------- |
| `--fp16` | `use_fp16=True` | V1 / V2（CUDA） |
| `--use-cuda-kernel` | `use_cuda_kernel=True` | V1 / V2（CUDA） |
| `--use-deepspeed` | `use_deepspeed=True` | V2 |
| `--use-accel` | `use_accel=True` | V2 |
| `--use-torch-compile` | `use_torch_compile=True` | V2 |

### Emotion / voice control（V2）

`--emo-audio-prompt`、`--emo-alpha`、`--emo-vector`、`--use-emo-text`、`--emo-text`、`--use-random`、`--interval-silence`（segment 间隔毫秒）。

### GPT decoder kwargs

以下参数会作为 `**generation_kwargs` 转发给自回归 decoder：

`--max-text-tokens-per-segment`、`--top-p`、`--top-k`、`--temperature`、`--length-penalty`、`--num-beams`、`--repetition-penalty`、`--max-mel-tokens`、`--no-do-sample`、`--verbose`。

### 示例

IndexTTS-2 zero-shot clone：

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-2 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --text-file /abs/text.txt --output /abs/out.wav \
    --fp16 --use-torch-compile \
    --max-text-tokens-per-segment 120 --temperature 0.8
```

克隆 + 情绪向量（80% sad）：

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-2 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --emo-vector "0,0,0.8,0,0,0,0,0" \
    --text-file /abs/text.txt --output /abs/out.wav
```

克隆 + 文本驱动情绪：

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-2 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --emo-text "你吓死我了！你是鬼吗？" --emo-alpha 0.6 \
    --text-file /abs/text.txt --output /abs/out.wav
```

Legacy IndexTTS-1.5：

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-1.5 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --text-file /abs/text.txt --output /abs/out.wav \
    --max-text-tokens-per-segment 120 --max-mel-tokens 600
```
