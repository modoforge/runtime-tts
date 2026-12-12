# tts-f5 runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone [F5-TTS](https://github.com/SWivid/F5-TTS) runtime for ModoForge.
Wraps `f5_tts.api.F5TTS` (upstream `>=1.1,<2`) behind ModoForge's TTS runtime
CLI contract, so the host can drive it locally or through Docker just like
any other tts-* runtime.

## Profiles

| Profile | Backend                       |
| ------- | ----------------------------- |
| `cpu`   | CPU torch                     |
| `cuda`  | CUDA torch (`--cuda <tag>`)   |

```bash
runtimes/tts-f5/scripts/install/install.sh cpu
runtimes/tts-f5/scripts/install/install.sh cuda --cuda cu124
```

The `[f5]` extra pulls in `f5-tts>=1.1.21,<2`, which itself brings the heavy
deps (`torch`, `torchaudio`, `transformers`, `vocos`, `librosa`, `hydra-core`,
`torchdiffeq`, `cached_path`, `ema_pytorch`, `x_transformers`, …).

## Provider and models

Provider: `f5-tts`.

### Supported models

| Model           | Status    | Notes                                |
| --------------- | --------- | ------------------------------------ |
| `F5TTS_v1_Base` | supported | default; cross-lingual zero-shot     |
| `F5TTS_Base`    | supported | legacy v0 base (vocos / bigvgan)     |
| `E2TTS_Base`    | supported | E2-TTS variant                       |

Custom fine-tuned weights can be loaded via `--ckpt-file` / `--vocab-file`
(see *Engine-specific options* below).

## Provider/model capability matrix

| Model | Voice presets | Emotion/style presets | Language / duration presets | Runtime knobs |
| ----- | ------------- | --------------------- | --------------------------- | ------------- |
| `F5TTS_v1_Base` | No built-in fixed voice list. Requires zero-shot `--reference-audio` + `--reference-text-file`; `clone` stores a reusable JSON descriptor. | No named emotion enum; F5 provides no emotion control surface. Style follows the reference clip and transcript. | Cross-lingual clone supported by reference conditioning. Duration can be fixed with `--fix-duration`. | Loading: `--ckpt-file`, `--vocab-file`, `--ode-method`, `--use-ema/--no-use-ema`, `--vocoder-local-path`, `--hf-cache-dir`. Inference: `--speed`, `--nfe-step`, `--cfg-strength`, `--sway-sampling-coef`, `--cross-fade-duration`, `--target-rms`, `--fix-duration`, `--remove-silence/--no-remove-silence`, `--seed`, `--sample-rate`. |
| `F5TTS_Base` | Same zero-shot reference-audio surface. | No emotion enum; style follows reference audio. | Same duration controls; legacy base is less cross-lingual than v1. | Same loading and inference knobs. |
| `E2TTS_Base` | Same zero-shot reference-audio surface. | No emotion enum; style follows reference audio. | Same duration controls. | Same loading and inference knobs. |

## Voice, style and cloning

F5-TTS is a **flow-matching, zero-shot voice cloning** model. There is no
training step on the host: you provide a short reference clip plus its
transcription and the model immediately speaks new text in that voice.

| Capability                | Supported | How                                                        |
| ------------------------- | :-------: | ---------------------------------------------------------- |
| Zero-shot voice cloning   | ✅        | `clone` registers a voice descriptor; `synthesize` uses it |
| Cross-lingual cloning     | ✅¹       | works best with `F5TTS_v1_Base`                            |
| Reference-conditioned TTS | ✅        | pass `--reference-audio` + `--reference-text-file` directly |
| Multiple voices per host  | ✅        | one JSON descriptor per voice, kept by the orchestrator    |
| Voice design (text-only)  | ❌        | F5-TTS requires a reference clip                           |
| Speaker fine-tuning       | ⚠️        | upstream supports it (`f5-tts_finetune-cli`); not exposed here. Load fine-tuned weights via `--ckpt-file` |
| Emotion / style tags      | ❌        | not modelled by F5-TTS                                     |
| Speed control             | ✅        | `--speed`                                                  |
| Duration locking          | ✅        | `--fix-duration <seconds>`                                 |
| Reproducibility           | ✅        | `--seed`                                                   |

¹ The reference clip's language can differ from `gen_text`; the v1 base
model is trained to follow the target script.

### Reference clip recipe

- 5–15 s of clean speech, mono, 24 kHz preferred (any sample rate is
  resampled internally).
- Provide an exact transcription of the clip in `--reference-text-file`.
- Avoid heavy background music / reverb — the model copies what it hears.

### Cloning workflow

1. **Register a voice** — freeze a reference clip + transcription into a
   JSON descriptor that the host stores under
   `<MODOFORGE_HOME>/voices/f5-tts/`:

   ```bash
   modoforge-tts-f5-runtime clone \
     --provider f5-tts \
     --model F5TTS_v1_Base \
     --device cuda \
     --reference-audio /abs/path/voice.wav \
     --reference-text-file /abs/path/voice.txt \
     --voice-out /abs/path/voices/alice.json
   ```

2. **Synthesize from the descriptor** (host normally does this; same args
   work directly):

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

Beyond the common `--provider / --model / --device / --text-file /
--output / --reference-audio / --reference-text-file / --sample-rate /
--speed` flags, the `synthesize` command
forwards the following knobs to `f5_tts.api.F5TTS` (constructor) and
`F5TTS.infer` (call). All are optional; omitting them keeps upstream
defaults so the runtime stays drop-in compatible with the host.

#### Model loading (`F5TTS(...)`)

| Flag                    | Type   | Default      | Description                                                    |
| ----------------------- | ------ | ------------ | -------------------------------------------------------------- |
| `--ckpt-file`           | path   | auto-pulled  | Override checkpoint (e.g. fine-tuned `.safetensors` / `.pt`). Accepts an absolute path or `hf://...` URI. |
| `--vocab-file`          | path   | bundled      | Custom `vocab.txt`                                             |
| `--ode-method`          | str    | `euler`      | ODE solver used by flow matching                               |
| `--use-ema/--no-use-ema`| bool   | enabled      | Toggle EMA weights                                             |
| `--vocoder-local-path`  | path   | auto-pulled  | Local vocos / bigvgan snapshot                                 |
| `--hf-cache-dir`        | path   | hf default   | HuggingFace cache dir for `cached_path` downloads              |

#### Inference (`F5TTS.infer(...)`)

| Flag                          | Type  | Upstream default | Description                                              |
| ----------------------------- | ----- | ---------------- | -------------------------------------------------------- |
| `--nfe-step`                  | int   | 32               | Number of denoising steps (quality vs latency)           |
| `--cfg-strength`              | float | 2.0              | Classifier-free guidance strength                        |
| `--sway-sampling-coef`        | float | -1.0             | Sway sampling coefficient                                |
| `--cross-fade-duration`       | float | 0.15             | Cross-fade between long-text chunks (seconds)            |
| `--target-rms`                | float | 0.1              | Target loudness RMS                                      |
| `--fix-duration`              | float | —                | Force generated audio to a fixed duration (seconds)      |
| `--remove-silence/--no-...`   | bool  | off              | Strip leading/trailing silence in generated wav          |
| `--seed`                      | int   | random           | RNG seed for reproducible inference                      |
| `--speed`                     | float | 1.0              | Generation speed multiplier (common flag, also forwarded)|

Tuning hints:

- Quality knobs that matter most: `--nfe-step` (try 16 for speed, 48–64
  for quality), `--cfg-strength` (1.5–2.5), `--seed` (lock for re-runs).
- For long lines, `--cross-fade-duration` smooths chunk boundaries.
- For dubbing where audio length is fixed, prefer `--fix-duration` over
  post-stretching.

## Model download and cache

```bash
modoforge-tts-f5-runtime models pull --provider f5-tts --model F5TTS_v1_Base
modoforge-tts-f5-runtime doctor      --provider f5-tts
modoforge-tts-f5-runtime providers list
```

Weights land under `$MODOFORGE_MODELS_DIR/tts_f5/<model>/`. Upstream lazy downloads are
kept under `$MODOFORGE_MODELS_DIR/tts_f5/_cache/huggingface` via `HF_HOME`, so
both local CLI and Docker images reuse the same Modoforge-controlled cache.
