# tts-gpt-sovits runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 GPT-SoVITS v4 TTS runtime。它只通过显式 CLI 契约被宿主消费。

## Highlights

- 纯 CLI；无 RPC、无 HTTP、无 JSON 协议。
- 所有运行参数均通过显式 flag 传入。`synthesize` 子命令暴露完整上游 `GPT_SoVITS.TTS_infer_pack.TTS.run` 请求契约（top-k、top-p、temperature、repetition penalty、batch size、text-split method、parallel inference、sample steps 等），并提供 `--inference-arg KEY=VALUE` 作为前向兼容 escape hatch。
- 重型 ML 依赖（`torch`、`transformers`、`pytorch-lightning`、`pyopenjtalk` 等）仅存在于该 runtime 包内，不泄漏到调用方环境。
- 提供等价交付形态：宿主专用 venv 或 Docker image。
- **唯一支持分支：GPT-SoVITS v4。** v2 / v3 checkpoint set 有意不纳入范围；v4 是上游对 v3 金属音问题的官方修复，并取代 v2 / v3。硬件变体（`cpu` / `cuda` / `apple-silicon`）通过独立 venv profile 管理；CUDA wheel tag 通过 `--cuda <tag>` 选择。

## Profiles

| Profile | Backend |
| ------- | ------- |
| `cpu` | CPU-only，慢但可移植。 |
| `cuda` | 通过 `--cuda <tag>` 选择 CUDA torch wheel。 |
| `apple-silicon` | macOS arm64 torch / MPS。 |

```bash
runtimes/tts-gpt-sovits/scripts/install/install.sh cpu
runtimes/tts-gpt-sovits/scripts/install/install.sh cuda --cuda cu121
runtimes/tts-gpt-sovits/scripts/install/install.sh cuda --cuda cu124
runtimes/tts-gpt-sovits/scripts/install/install.sh apple-silicon
```

每个 profile 位于 `~/.modoforge/runtimes/tts-gpt-sovits/<profile>/.venv`，彼此独立。

`--cuda` 与其他 torch-based `tts-*` runtime 保持一致：先按 CUDA tag 选择 PyTorch wheel index，再安装 runtime extra。默认 CUDA tag 为 `cu124`；当驱动/runtime 栈需要其他 PyTorch wheel tag 时，可显式传 `--cuda cu121` 等 tag。

## Provider and models

| Provider | Kind | Extras | 说明 |
| -------- | ---- | ------ | ---- |
| `gpt-sovits` | TTS | `[gpt-sovits]` | zero-shot clone，48 kHz native。 |

支持的模型标识：

| Provider | Supported models |
| -------- | ---------------- |
| `gpt-sovits` | `gpt-sovits-v4` |

## Provider/model capability matrix

| Model | 声音预设 | 情绪/风格预设 | 语言预设 | Runtime 参数 |
| ----- | -------- | -------------- | -------- | ------------ |
| `gpt-sovits-v4` | 无内置固定 voice list。一个 voice 是显式 tuple：`--gpt-model`、`--sovits-model`、`--reference-audio`、`--reference-text-file`、`--reference-language`；`clone` 会把该 tuple 保存为 JSON descriptor。可选 `--prompt-cache-dir` 会物化 `reference.wav`、`reference.txt` 和 `modoforge_voice_cache.json`。 | 无命名 emotion enum。情绪/韵律由参考音频/文本，以及替换微调后的 GPT / SoVITS checkpoint 控制。 | 公共语言别名：`zh`、`en`、`ja`、`ko`、`yue`、`auto`、`auto_yue`。上游透传代码：`all_zh`、`all_ja`、`all_ko`、`all_yue`。`--reference-language` 和 `--target-language` 均必填。 | 文本切分：`--text-split-method cut0|cut1|cut2|cut3|cut4|cut5`。采样：`--top-k`、`--top-p`、`--temperature`、`--repetition-penalty`、`--seed`。批处理/延迟：`--batch-size`、`--batch-threshold`、`--split-bucket/--no-split-bucket`、`--parallel-infer/--no-parallel-infer`。时序/音频：`--speed`、`--fragment-interval`、`--sample-steps`（4/8/16/32）、`--sample-rate`。精度/兼容：`--fp16/--no-fp16`、`--inference-arg KEY=VALUE`。 |

## Dependencies

[pyproject.toml](pyproject.toml) 中的 optional dependency set 与上游 GPT-SoVITS v4 / v2Pro `requirements.txt` 对齐，包括 torch 2.3–2.7、transformers 4.40–4.54、peft、pytorch-lightning、jieba / jieba-fast、g2pw、pyopenjtalk、split-lang、fast-langdetect、x-transformers、rotary-embedding-torch、onnxruntime 等。拉取新上游 commit 后，应重新 resolve profile venv，以跟踪最新 upper bounds。

## Voice, style and cloning

GPT-SoVITS 是 **zero-shot** TTS 引擎：一个 “voice” 完全由 4 元组描述：

```text
(GPT ckpt s1*.ckpt, SoVITS ckpt s2G*.pth, reference_audio.wav, reference_text)
```

不需要预先训练或 speaker enrolment。各组件对克隆声音的影响如下：

| 组件 | 作用 | 如何定制 |
| ---- | ---- | -------- |
| `--gpt-model` | T2S（文本 → semantic tokens）韵律 / 节奏模型 | 替换为其他 `s1*.ckpt`（预训练或按说话人微调）。 |
| `--sovits-model` | VITS / vocoder 音色 + 声学模型 | 替换为其他 `s2G*.pth`（预训练或按说话人微调）。 |
| `--reference-audio` | 3–10 秒干净样本，驱动音色、韵律和情绪 | 提供目标说话人的任意干净样本。 |
| `--reference-text-file` | 参考音频转录（不做 normalization） | 精确转录可改善韵律对齐。 |
| `--reference-language` | prompt 语言，控制 G2P pipeline | `zh` / `en` / `ja` / `ko` / `yue` / `auto` / `auto_yue`。 |

### `clone` workflow（冻结 voice profile）

`modoforge-tts-gpt-sovits-runtime clone` **不会训练**，而是把 4 元组及可选 metadata 冻结成不透明 JSON voice descriptor，由调用方保存到自己的 voice registry。后续每次 `synthesize` 都会重放同一 descriptor。

```bash
modoforge-tts-gpt-sovits-runtime clone \
  --provider gpt-sovits \
  --device cpu \
  --gpt-model    /abs/.../s1xxx.ckpt \
  --sovits-model /abs/.../s2Gxxx.pth \
  --reference-audio     /abs/ref.wav \
  --reference-text-file /abs/ref.txt \
  --reference-language  zh \
  --voice-out /abs/voice.json \
  --prompt-cache-dir /abs/cache/<voice-id>
```

传入 `--prompt-cache-dir` 时，runtime 会把参考音频和转录复制到该目录，并写入 `modoforge_voice_cache.json` manifest（`schema_version=1`、`cache_status="unmaterialized"`，以及 `extra_identity` 下的 GPT/SoVITS ckpt 指纹）。后续 `synthesize` 可传 `--prompt-cache-dir`，从缓存目录读取 reference，无需重新解析原始路径。

### 自带微调权重

如果你使用上游 GPT-SoVITS trainer 对某个说话人进行微调，只需将 `--gpt-model` 和 `--sovits-model` 指向生成的 `s1*.ckpt` / `s2G*.pth` 文件。runtime 会根据 SoVITS checkpoint 自动检测模型版本（`v1` / `v2` / `v2Pro` / `v2ProPlus` / `v3` / `v4`），并路由到对应 vocoder 路径。

## Model sources, weights and cache

GPT-SoVITS 上游未发布到 PyPI。`scripts/install/install.sh` 会在源码缺失时自动 clone；v4 pretrained bundle 仍需预先放置到本地：

```text
<install_root>/third_party/GPT-SoVITS/        # https://github.com/RVC-Boss/GPT-SoVITS
$MODOFORGE_MODELS_DIR/tts_gpt_sovits/pretrained/  # cnhubert, chinese-roberta-wwm-ext-large, vocoder, ...
$MODOFORGE_MODELS_DIR/tts_gpt_sovits/v4/          # your trained / downloaded v4 ckpts
```

GitHub 慢或不通时，可设置 `MODOFORGE_GITHUB_MIRROR` 走镜像，例如：

```bash
MODOFORGE_GITHUB_MIRROR=https://gh-proxy.com/ \
  runtimes/tts-gpt-sovits/scripts/install/install.sh cuda --cuda cu124
```

v4 pretrained bundle 布局严格跟随上游 `pretrained_models` 目录。runtime 会设置 `GPT_SOVITS_PRETRAINED_DIR`，让上游配置（`GPT_SoVITS/configs/tts_infer.yaml`）无需代码 patch 即可解析正确权重。

`models pull --model gpt-sovits-v4` 会从 `lj1995/GPT-SoVITS` 把 v4 bundle 下载到 `$MODOFORGE_MODELS_DIR/tts_gpt_sovits/pretrained`；Hub 客户端失败时回退为逐文件直接下载。

## CLI reference

### 最小 `synthesize`

```bash
modoforge-tts-gpt-sovits-runtime synthesize \
  --provider gpt-sovits \
  --device cuda:0 \
  --gpt-model    /abs/.../s1xxx.ckpt \
  --sovits-model /abs/.../s2Gxxx.pth \
  --reference-audio      /abs/ref.wav \
  --reference-text-file  /abs/ref.txt \
  --reference-language   zh \
  --text-file       /abs/text.txt \
  --target-language zh \
  --output /abs/out.wav
```

### GPT-SoVITS 专属完整参数

下列 flag 均镜像上游 `TTS.run(inputs)` 请求 schema；省略时使用上游默认值：

| Flag | Default | Upstream key | 说明 |
| ---- | ------- | ------------ | ---- |
| `--text-split-method` | `cut0` | `text_split_method` | `cut0`/`cut1`/`cut2`/`cut3`/`cut4`/`cut5`。 |
| `--top-k` | `15` | `top_k` | GPT sampling。 |
| `--top-p` | `1.0` | `top_p` | GPT sampling。 |
| `--temperature` | `1.0` | `temperature` | GPT sampling。 |
| `--repetition-penalty` | `1.35` | `repetition_penalty` | T2S repetition penalty。 |
| `--batch-size` | `1` | `batch_size` | parallel inference batch size。 |
| `--batch-threshold` | `0.75` | `batch_threshold` | batch-split threshold。 |
| `--split-bucket / --no-…` | on | `split_bucket` | 开关 batch bucketing。 |
| `--speed` | `1.0` | `speed_factor` | 输出速度倍率。 |
| `--fragment-interval` | `0.3` | `fragment_interval` | fragment 间静音（秒）。 |
| `--seed` | `-1` | `seed` | `-1` 表示随机。 |
| `--parallel-infer / --no-…` | on | `parallel_infer` | parallel inference path。 |
| `--sample-steps` | unset | `sample_steps` | v4：4/8/16/32。 |
| `--fp16 / --no-fp16` | auto | `TTS_Config.is_half` | 默认 cuda 用 fp16，其它用 fp32。 |
| `--prompt-cache-dir DIR` | none | runtime feature | 复用 materialized voice cache 目录。 |
| `--inference-arg KEY=VALUE` | none | 合并到 `inputs` | 可重复 JSON-typed pass-through escape hatch。 |

完整定制示例：

```bash
modoforge-tts-gpt-sovits-runtime synthesize \
  --provider gpt-sovits --device cuda:0 \
  --gpt-model    /abs/s1.ckpt --sovits-model /abs/s2G.pth \
  --reference-audio /abs/ref.wav --reference-text-file /abs/ref.txt \
  --reference-language zh \
  --text-file /abs/text.txt --target-language zh \
  --output /abs/out.wav \
  --top-k 20 --top-p 0.7 --temperature 0.6 --repetition-penalty 1.2 \
  --text-split-method cut5 --speed 1.05 --batch-size 4 \
  --sample-steps 32 \
  --inference-arg streaming_mode=false --inference-arg overlap_length=2
```

### 其他子命令

```bash
modoforge-tts-gpt-sovits-runtime clone        # 冻结 zero-shot voice profile
modoforge-tts-gpt-sovits-runtime doctor       # runtime 健康检查
modoforge-tts-gpt-sovits-runtime providers list
modoforge-tts-gpt-sovits-runtime models pull --model gpt-sovits-v4
```

## License notes

GPT-SoVITS 本身为 MIT，但其依赖树部分组件（尤其是日语音素化所用 `pyopenjtalk`）有各自许可证；再分发前请检查上游 `requirements.txt`。克隆真实人物声音需要取得说话人明确授权。
