# tts-chatterbox runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 Resemble AI Chatterbox TTS runtime。它采用 MIT 许可证，支持 zero-shot voice cloning，并提供 emotion / exaggeration 控制。

## Profiles

| Profile | 后端 |
| ------- | ---- |
| `cpu`   | CPU torch |
| `cuda`  | CUDA torch（`--cuda <tag>`） |

```bash
runtimes/tts-chatterbox/scripts/install/install.sh cpu
runtimes/tts-chatterbox/scripts/install/install.sh cuda                # 默认 cu124
runtimes/tts-chatterbox/scripts/install/install.sh cuda --cuda cu126
```

## Provider and models

Provider: `chatterbox`。

### 支持的模型

| Model | 状态 | 语言 | 说明 |
| ----- | ---- | ---- | ---- |
| `ResembleAI/chatterbox` | supported | English | 原始 500M zero-shot voice cloning 模型，支持 CFG / exaggeration 控制。 |
| `ResembleAI/chatterbox-multilingual` | supported | 23+ | 500M zero-shot 模型。可用 `--multilingual-t3-model {v2,v3}` 选择 T3 checkpoint（上游默认 `v2`）。 |
| `ResembleAI/chatterbox-turbo` | supported | English | 350M 低延迟模型，原生支持 paralinguistic tags（`[laugh]`、`[chuckle]`、`[cough]`、`[sigh]` 等）。 |

runtime pin `chatterbox-tts==0.1.7`，即当前 PyPI 上游 release。provider 直接使用上游 import path：`chatterbox.tts.ChatterboxTTS`、`chatterbox.mtl_tts.ChatterboxMultilingualTTS`、`chatterbox.tts_turbo.ChatterboxTurboTTS`。传给 `generate()` 的 kwargs 会按当前模型签名过滤，因此模型专属参数（如 `top_k`、`norm_loudness`、`language_id`）只会在当前 Chatterbox 模型接受时转发。

`chatterbox-multilingual` 支持的语言：Arabic (`ar`)、Danish (`da`)、German (`de`)、Greek (`el`)、English (`en`)、Spanish (`es`)、Finnish (`fi`)、French (`fr`)、Hebrew (`he`)、Hindi (`hi`)、Italian (`it`)、Japanese (`ja`)、Korean (`ko`)、Malay (`ms`)、Dutch (`nl`)、Norwegian (`no`)、Polish (`pl`)、Portuguese (`pt`)、Russian (`ru`)、Swedish (`sv`)、Swahili (`sw`)、Turkish (`tr`)、Chinese (`zh`)。

## Provider/model capability matrix

| Model | 声音预设 | 情绪/风格预设 | 语言预设 | Runtime 参数 |
| ----- | -------- | -------------- | -------- | ------------ |
| `ResembleAI/chatterbox` | 无固定 voice list。使用 zero-shot `--reference-audio`；若省略，则在模型支持时使用上游默认 voice。`clone` 保存 JSON descriptor（`kind=chatterbox-zero-shot`）。 | `--exaggeration` 控制情绪/强度；`--cfg-weight` 控制风格贴合度/节奏。无命名 emotion enum。 | 面向英文；此模型会忽略 `--language`。 | `--temperature`、`--repetition-penalty`、`--min-p`、`--top-p`、`--seed`、`--sample-rate`。 |
| `ResembleAI/chatterbox-multilingual` | 无固定 voice list。使用 zero-shot `--reference-audio`；若省略，则在模型支持时使用上游默认 voice。`clone` 会在 descriptor 中保存参考语言。 | `--exaggeration` 和 `--cfg-weight`；无命名 emotion enum。 | `ar`、`da`、`de`、`el`、`en`、`es`、`fi`、`fr`、`he`、`hi`、`it`、`ja`、`ko`、`ms`、`nl`、`no`、`pl`、`pt`、`ru`、`sv`、`sw`、`tr`、`zh`；省略 `--language` 时默认 `en`。 | `--multilingual-t3-model v2|v3`、`--temperature`、`--repetition-penalty`、`--min-p`、`--top-p`、`--seed`、`--sample-rate`。 |
| `ResembleAI/chatterbox-turbo` | 无固定 voice list。使用 zero-shot `--reference-audio`；若省略，则在模型支持时使用上游默认 voice。 | 不支持 `--exaggeration` / `--cfg-weight`；paralinguistic tags 直接嵌入输入文本，例如 `[laugh]`、`[chuckle]`、`[cough]`、`[sigh]`。 | 面向英文；此模型会忽略 `--language`。 | `--temperature`、`--repetition-penalty`、`--top-p`、`--top-k`、`--norm-loudness/--no-norm-loudness`、`--seed`、`--sample-rate`。 |

## Voice, style and cloning

Chatterbox 是 zero-shot voice cloning 模型族：你**无需训练**每个声音的 checkpoint。只需提供目标说话人的短参考音频（约 6–15 秒干净语音），Chatterbox 即可基于该声音合成新文本。runtime 在此基础上暴露三层控制。

### 1. Voice descriptors（registry-friendly cloning）

`clone` 会把参考音频路径和转录冻结为 JSON voice descriptor，兼容 ModoForge voice registry。后续 `synthesize` 调用会重新加载 descriptor，并把音频作为 `audio_prompt_path` 传回 Chatterbox。转录会保留用于审计和 registry 一致性，但 Chatterbox 合成时不消费该文本。

```bash
modoforge-tts-chatterbox-runtime clone \
  --provider chatterbox \
  --model ResembleAI/chatterbox-multilingual \
  --device cuda \
  --reference-audio /abs/path/alice.wav \
  --reference-text-file /abs/path/alice.txt \
  --voice-out /abs/path/voices/alice.json
```

### 2. Direct prompt cloning（无 descriptor）

如果不使用 registry，可直接在 `synthesize` 中传 `--reference-audio`。这与上游用法一一对应：

```bash
modoforge-tts-chatterbox-runtime synthesize \
  --provider chatterbox \
  --model ResembleAI/chatterbox-multilingual \
  --device cuda \
  --text-file /abs/path/text.txt \
  --output /abs/path/alice.wav \
  --reference-audio /abs/path/alice.wav \
  --reference-text-file /abs/path/alice.txt \
  --language zh
```

若未传 `--reference-audio`，Chatterbox 会在模型支持时回退到内置默认 voice。

### 3. Voice customization knobs

Chatterbox 不支持纯文本 voice design，也没有原生 speech-rate 参数，因此框架层 `speed` 选项不会转发给该 runtime。声音定制通过“参考音频 + 控制参数”完成；runtime CLI 暴露三个模型族的所有上游 `generate()` 参数。

| 能力 | Flag | 模型 |
| ---- | ---- | ---- |
| Zero-shot voice cloning（registry descriptor） | `clone --reference-audio ... --reference-text-file ... --voice-out` | all |
| Zero-shot voice cloning（direct prompt） | `synthesize --reference-audio ...` | all |
| 多语言输出 | `--language <id>`（例如 `en`、`zh`、`fr`） | multilingual |
| 多语言 T3 checkpoint | `--multilingual-t3-model {v2,v3}` | multilingual |
| 情绪 / 强度 | `--exaggeration <float>`（约 `0.25–2.0`，中性 `0.5`） | tts, mtl |
| 风格贴合 / 节奏 | `--cfg-weight <float>`（`0.0–1.0`，更低 = 更慢 / 更少 guidance） | tts, mtl |
| 采样温度 | `--temperature <float>` | all |
| 重复控制 | `--repetition-penalty <float>`（≥ 1.0） | all |
| Nucleus sampling | `--top-p <float>` | all |
| Min-p sampling | `--min-p <float>`（设 `0` 禁用） | tts, mtl |
| Top-k sampling | `--top-k <int>` | turbo |
| 响度归一化（-27 LUFS） | `--norm-loudness` / `--no-norm-loudness` | turbo |
| 可复现性 | `--seed <int>`（生成前设置 `torch` + `torch.cuda` seed） | all |
| Paralinguistic tags | 写入 `--text-file`，如 `[laugh]`、`[chuckle]`、`[cough]` | turbo |
| 输出采样率覆盖 | `--sample-rate <int>`（默认模型 `sr`，通常 24 kHz） | all |

注意：

- Chatterbox-Turbo 原生忽略 `cfg_weight`、`exaggeration`、`min_p`。传入这些参数是无害的（runtime 会按模型过滤），但不会生效，这与上游行为一致。
- `chatterbox-multilingual` 做语言迁移时，可设置 `--cfg-weight 0`，减少参考音频口音泄漏到目标语言。
- 使用 `--multilingual-t3-model v3` 可加载 v3 多语言 checkpoint；省略该 flag 或传 `v2` 则保持上游默认。
- 每个生成音频都会嵌入上游 Chatterbox 施加的 inaudible Resemble PerTh watermark。

## CLI examples

### 多语言克隆

```bash
modoforge-tts-chatterbox-runtime synthesize \
  --provider chatterbox \
  --model ResembleAI/chatterbox-multilingual \
  --device cuda \
  --text-file /abs/path/text.txt \
  --output /abs/path/out.wav \
  --reference-audio /abs/path/ref.wav \
  --language zh \
  --multilingual-t3-model v3 \
  --exaggeration 0.7 \
  --cfg-weight 0.3 \
  --temperature 0.8 \
  --repetition-penalty 1.2 \
  --min-p 0.05 \
  --top-p 1.0 \
  --seed 42
```

### Turbo + paralinguistic tags

```bash
modoforge-tts-chatterbox-runtime synthesize \
  --provider chatterbox \
  --model ResembleAI/chatterbox-turbo \
  --device cuda \
  --text-file /abs/path/text.txt \
  --output /abs/path/out.wav \
  --reference-audio /abs/path/ref.wav \
  --temperature 0.8 \
  --top-p 0.95 \
  --top-k 1000 \
  --repetition-penalty 1.2 \
  --norm-loudness \
  --seed 42
```

`text.txt` 可包含如下 tag：

```text
Hi there, Sarah here from MochaFone calling you back [chuckle], have you got
one minute to chat about the billing issue?
```

合成前，模型专属参数会按当前 Chatterbox `generate()` 签名过滤。这让一个 CLI surface 能覆盖最广泛的 Chatterbox 控制项，同时避免参数只存在于另一个模型族时导致失败。
