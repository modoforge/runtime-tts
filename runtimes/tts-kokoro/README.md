# tts-kokoro runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone Kokoro-82M native TTS runtime for ModoForge. It uses the upstream `kokoro` package and PyTorch directly as a single native inference path.

Backed by `kokoro>=0.9.4,<1`, `KModel`, `KPipeline`, native checkpoints and native voice tensors.

Requires Python 3.10, 3.11, or 3.12. The upstream native Kokoro package does not publish compatible `kokoro>=0.9.4,<1` wheels for Python 3.13, so the installer automatically avoids 3.13 unless `PYTHON_BIN` points to an unsupported interpreter, in which case it exits with a clear error.

## Profiles

| Profile | Backend |
| ------- | ------- |
| `cpu` | PyTorch CPU |
| `cuda` | PyTorch CUDA |
| `apple-silicon` | PyTorch MPS |

Install:

```bash
runtimes/tts-kokoro/scripts/install/install.sh cpu
runtimes/tts-kokoro/scripts/install/install.sh cuda --cuda cu124
runtimes/tts-kokoro/scripts/install/install.sh apple-silicon
```

Override the interpreter when needed:

```bash
PYTHON_BIN=/opt/homebrew/bin/python3.12 runtimes/tts-kokoro/scripts/install/install.sh cpu
```

The default Kokoro install includes `misaki[zh]` and `espeakng-loader`. The latter provides a private `libespeak-ng` and language data inside the runtime venv, so `sudo apt install espeak-ng` and a system executable on `PATH` are not required. `hexgrad/Kokoro-82M-v1.1-zh` text input is phonemised by the native Kokoro pipeline. Custom builds can still override the private assets with `--espeak-lib` and `--espeak-data`.

## Provider And Models

Provider: `kokoro`.

| Model | Notes |
| ----- | ----- |
| `hexgrad/Kokoro-82M` | English-first v1.0 checkpoint, 24 kHz output. |
| `hexgrad/Kokoro-82M-v1.1-zh` | Adds Mandarin and uses the model `config.json` vocab map. |

`models pull --model <id>` fetches native `config.json`, `model.pth` and `voices/*.pt` assets into `$MODOFORGE_MODELS_DIR/tts_kokoro/<model-stem>/`. `--provider` defaults to `kokoro`. Downloading takes no device and does not require a GPU.

If Hugging Face is behind a proxy or mirror, set `MODOFORGE_HF_ENDPOINT` or `HF_ENDPOINT`, for example:

```bash
MODOFORGE_HF_ENDPOINT=https://hf-mirror.com \
  modoforge-tts-kokoro-runtime models pull --model hexgrad/Kokoro-82M
```

The downloader first tries `huggingface_hub` so the normal cache is reused. If the Hub metadata request fails because a proxy or mirror does not support the expected HEAD response, it falls back to a direct `resolve/main/...` download into the native asset directory. Direct downloads preserve partial files and resume with HTTP Range requests. They retry 8 times by default; use `MODOFORGE_HF_DOWNLOAD_RETRIES` and `MODOFORGE_HF_DOWNLOAD_TIMEOUT` to adjust the retry count and per-request timeout.

## Capabilities

| Model | Voice presets | Language presets | Runtime knobs |
| ----- | ------------- | ---------------- | ------------- |
| `hexgrad/Kokoro-82M` | Fixed presets loaded from native `voices/*.pt`; select with `--voice`, blend with `--blend`, or replay a frozen `.pt` file with `--voice-file`. | Default `en-us`; `--language` selects the Kokoro pipeline language after normalization. | `--voice`, `--blend`, `--voice-file`, `--vocab-config`, `--is-phonemes`, `--trim/--no-trim`, `--espeak-lib`, `--espeak-data`, `--speed`, `--sample-rate`. |
| `hexgrad/Kokoro-82M-v1.1-zh` | Fixed presets loaded from native `voices/*.pt`; select with `--voice`, `--blend`, or `--voice-file`. | Default `cmn`; `config.json` is loaded unless overridden with `--vocab-config`. | Same Kokoro-specific knobs as v1.0. |

Kokoro does not support reference-audio cloning. It does support voice style vectors: a preset can be selected directly, several presets can be blended, and the resulting tensor can be frozen as `voice.pt`.

## Voice Profiles

| Flag | Semantics |
| ---- | --------- |
| `--voice af_bella` | Use a single preset id. |
| `--blend "a=0.6,b=0.4"` | Weighted blend of two or more presets; weights are renormalized to sum to 1.0. |
| `--voice-file /abs/x.pt` | Load a previously frozen native style tensor from disk. |

List model presets:

```bash
modoforge-tts-kokoro-runtime voices list \
  --provider kokoro --model hexgrad/Kokoro-82M
```

Freeze a preset or blend into a portable `.pt` profile:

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

Frozen profiles are written as `voice.pt` inside the artifact directory and can then be replayed via `--voice-file`.

## Multi-Voice Batch

Use `synthesize-segments` when one dialogue contains multiple Kokoro voices. Each segment uses a native selector (`voice`, `blend` or `voice_file`); the runtime writes one WAV per segment and does not mix audio:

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

`--device` is passed to PyTorch. Use `cpu`, `cuda`, `cuda:0` or `mps`. The `apple-silicon` install profile enables `PYTORCH_ENABLE_MPS_FALLBACK=1`.
