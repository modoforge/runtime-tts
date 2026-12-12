# tts-kokoro runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 Kokoro-82M 原生 TTS runtime。它直接使用上游 `kokoro` 包和 PyTorch，保持单一原生推理路径。

底层基于 `kokoro>=0.9.4,<1`、`KModel`、`KPipeline`、原生 checkpoint 和原生 voice tensor。

需要 Python 3.10、3.11 或 3.12。上游原生 Kokoro 包没有为 Python 3.13 发布兼容的 `kokoro>=0.9.4,<1` wheel，因此安装脚本会自动避开 3.13；如果显式传入的 `PYTHON_BIN` 不兼容，会直接给出清晰错误。

## Profiles

| Profile | 后端 |
| ------- | ---- |
| `cpu` | PyTorch CPU |
| `cuda` | PyTorch CUDA |
| `apple-silicon` | PyTorch MPS |

安装：

```bash
runtimes/tts-kokoro/scripts/install/install.sh cpu
runtimes/tts-kokoro/scripts/install/install.sh cuda --cuda cu124
runtimes/tts-kokoro/scripts/install/install.sh apple-silicon
```

需要时可以显式指定解释器：

```bash
PYTHON_BIN=/opt/homebrew/bin/python3.12 runtimes/tts-kokoro/scripts/install/install.sh cpu
```

默认 Kokoro 安装包含 `misaki[zh]` 和 `espeakng-loader`。后者在 runtime venv 中提供私有 `libespeak-ng` 及语言数据，不需要 `sudo apt install espeak-ng`，也不依赖系统 `PATH`。`hexgrad/Kokoro-82M-v1.1-zh` 的文本会由原生 Kokoro pipeline 做 phonemize；如需使用自定义构建，仍可通过 `--espeak-lib` 和 `--espeak-data` 覆盖私有资源。

## Provider And Models

Provider: `kokoro`。

| Model | 说明 |
| ----- | ---- |
| `hexgrad/Kokoro-82M` | English-first v1.0 checkpoint，24 kHz 输出。 |
| `hexgrad/Kokoro-82M-v1.1-zh` | 增加普通话，并使用模型自带 `config.json` vocab map。 |

`models pull --model <id>` 会把原生 `config.json`、`model.pth` 和 `voices/*.pt` 拉取到 `$MODOFORGE_MODELS_DIR/tts_kokoro/<model-stem>/`。`--provider` 默认 `kokoro`。下载不接受设备参数，也不需要 GPU。

如果 Hugging Face 需要走代理或镜像，可以设置 `MODOFORGE_HF_ENDPOINT` 或 `HF_ENDPOINT`，例如：

```bash
MODOFORGE_HF_ENDPOINT=https://hf-mirror.com \
  modoforge-tts-kokoro-runtime models pull --model hexgrad/Kokoro-82M
```

下载器会先尝试 `huggingface_hub`，以复用标准缓存；如果代理或镜像不支持它需要的 HEAD 元数据响应，则 fallback 到直接请求 `resolve/main/...` 并写入原生 asset 目录。直接下载会保留 partial 文件，并通过 HTTP Range 请求断点续传；默认重试 8 次，可使用 `MODOFORGE_HF_DOWNLOAD_RETRIES` 和 `MODOFORGE_HF_DOWNLOAD_TIMEOUT` 调整重试次数与单次请求超时。

## Capabilities

| Model | 声音预设 | 语言预设 | Runtime 参数 |
| ----- | -------- | -------- | ------------ |
| `hexgrad/Kokoro-82M` | 固定 preset 从原生 `voices/*.pt` 加载；使用 `--voice` 选择，使用 `--blend` 混合，或使用 `--voice-file` 重放冻结的 `.pt`。 | 默认 `en-us`；`--language` 归一化后选择 Kokoro pipeline 语言。 | `--voice`、`--blend`、`--voice-file`、`--vocab-config`、`--is-phonemes`、`--trim/--no-trim`、`--espeak-lib`、`--espeak-data`、`--speed`、`--sample-rate`。 |
| `hexgrad/Kokoro-82M-v1.1-zh` | 固定 preset 从原生 `voices/*.pt` 加载；使用 `--voice`、`--blend` 或 `--voice-file`。 | 默认 `cmn`；除非用 `--vocab-config` 覆盖，否则加载模型自带 `config.json`。 | 同 v1.0 的 Kokoro 专属参数。 |

Kokoro 不支持 reference-audio cloning。它支持 voice style vector：可以直接选择 preset、混合多个 preset，并把结果冻结成 `voice.pt`。

## Voice Profiles

| Flag | 语义 |
| ---- | ---- |
| `--voice af_bella` | 使用单个 preset id。 |
| `--blend "a=0.6,b=0.4"` | 按权重混合两个或更多 preset；权重会重新归一化到 1.0。 |
| `--voice-file /abs/x.pt` | 从磁盘加载先前冻结的原生 style tensor。 |

列出模型自带 preset：

```bash
modoforge-tts-kokoro-runtime voices list \
  --provider kokoro --model hexgrad/Kokoro-82M
```

将 preset 或 blend 冻结成可移植 `.pt` profile：

```bash
modoforge-tts-kokoro-runtime design \
  --provider kokoro --model hexgrad/Kokoro-82M --device cpu \
  --voice af_bella \
  --artifact-dir /abs/profiles/bella

modoforge-tts-kokoro-runtime design \
  --provider kokoro --model hexgrad/Kokoro-82M --device cpu \
  --blend "af_bella=0.6,am_michael=0.4" \
  --artifact-dir /abs/profiles/bella_michael
```

冻结 profile 会写入 artifact directory 下的 `voice.pt`，之后可通过 `--voice-file` 重放。

## Multi-Voice Batch

同一段对话包含多个 Kokoro voice 时，使用 `synthesize-segments`。每个 segment 使用原生选择器（`voice`、`blend` 或 `voice_file`）；runtime 只写逐段 WAV，不做混音：

```json
{
  "segments": [
    {"id": "a", "text": "Hello.", "voice": "af_bella"},
    {"id": "b", "text": "Hi.", "blend": "af_bella=0.6,am_michael=0.4"},
    {"id": "c", "text": "Again.", "voice_file": "/abs/profiles/bella.pt"}
  ]
}
```

## CLI Reference

```bash
modoforge-tts-kokoro-runtime synthesize \
  --provider kokoro \
  --model hexgrad/Kokoro-82M \
  --device cpu \
  --voice af_bella \
  --input "Hello from Kokoro." \
  --output /abs/out.wav
```

`--device` 会传给 PyTorch。可使用 `cpu`、`cuda`、`cuda:0` 或 `mps`。`apple-silicon` 安装 profile 会启用 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
