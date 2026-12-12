# tts-chatterbox runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone Resemble AI Chatterbox TTS runtime for ModoForge. MIT-licensed
zero-shot voice cloning with emotion/exaggeration controls.

## Profiles

| Profile | Backend                      |
| ------- | ---------------------------- |
| `cpu`   | CPU torch                    |
| `cuda`  | CUDA torch (`--cuda <tag>`)  |

```bash
runtimes/tts-chatterbox/scripts/install/install.sh cpu
runtimes/tts-chatterbox/scripts/install/install.sh cuda                # default cu124
runtimes/tts-chatterbox/scripts/install/install.sh cuda --cuda cu126
```

## Provider and models

Provider: `chatterbox`.

### Supported models

| Model                                | Status     | Languages | Notes |
| ------------------------------------ | ---------- | --------- | ----- |
| `ResembleAI/chatterbox`              | supported  | English   | Original 500M zero-shot voice cloning with CFG / exaggeration controls. |
| `ResembleAI/chatterbox-multilingual` | supported  | 23+       | 500M zero-shot model. Selectable T3 checkpoint via `--multilingual-t3-model {v2,v3}` (upstream default `v2`). |
| `ResembleAI/chatterbox-turbo`        | supported  | English   | 350M low-latency model with native paralinguistic tags (`[laugh]`, `[chuckle]`, `[cough]`, `[sigh]`, ...). |

The runtime pins `chatterbox-tts==0.1.7`, the current upstream release on
PyPI. The provider uses upstream import paths directly:
`chatterbox.tts.ChatterboxTTS`, `chatterbox.mtl_tts.ChatterboxMultilingualTTS`,
and `chatterbox.tts_turbo.ChatterboxTurboTTS`. The `generate()` kwargs we pass
are filtered against the active model's signature, so model-specific knobs
(`top_k`, `norm_loudness`, `language_id`, ...) are only forwarded when the
selected Chatterbox model accepts them.

Supported multilingual languages (when using `chatterbox-multilingual`):
Arabic (`ar`), Danish (`da`), German (`de`), Greek (`el`), English (`en`),
Spanish (`es`), Finnish (`fi`), French (`fr`), Hebrew (`he`), Hindi (`hi`),
Italian (`it`), Japanese (`ja`), Korean (`ko`), Malay (`ms`), Dutch (`nl`),
Norwegian (`no`), Polish (`pl`), Portuguese (`pt`), Russian (`ru`), Swedish
(`sv`), Swahili (`sw`), Turkish (`tr`), Chinese (`zh`).

## Provider/model capability matrix

| Model | Voice presets | Emotion/style presets | Language presets | Runtime knobs |
| ----- | ------------- | --------------------- | ---------------- | ------------- |
| `ResembleAI/chatterbox` | No fixed voice list. Uses zero-shot `--reference-audio`; if omitted, upstream default voice is used when available. `clone` stores a JSON descriptor (`kind=chatterbox-zero-shot`). | `--exaggeration` controls emotion/intensity; `--cfg-weight` controls style adherence / pacing. No named emotion enum. | English-oriented; `--language` is ignored for this model. | `--temperature`, `--repetition-penalty`, `--min-p`, `--top-p`, `--seed`, `--sample-rate`. |
| `ResembleAI/chatterbox-multilingual` | No fixed voice list. Uses zero-shot `--reference-audio`; if omitted, upstream default voice is used when available. `clone` can store the multilingual `--language` id in the descriptor. | `--exaggeration` and `--cfg-weight`; no named emotion enum. | `ar`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `ms`, `nl`, `no`, `pl`, `pt`, `ru`, `sv`, `sw`, `tr`, `zh`; default `en` when `--language` is omitted. | `--multilingual-t3-model v2|v3`, `--temperature`, `--repetition-penalty`, `--min-p`, `--top-p`, `--seed`, `--sample-rate`. |
| `ResembleAI/chatterbox-turbo` | No fixed voice list. Uses zero-shot `--reference-audio`; if omitted, upstream default voice is used when available. | No `--exaggeration` / `--cfg-weight`; paralinguistic tags are text presets embedded in the input, e.g. `[laugh]`, `[chuckle]`, `[cough]`, `[sigh]`. | English-oriented; `--language` is ignored for this model. | `--temperature`, `--repetition-penalty`, `--top-p`, `--top-k`, `--norm-loudness/--no-norm-loudness`, `--seed`, `--sample-rate`. |

## Voice, style and cloning

Chatterbox is a zero-shot voice cloning family: you do **not** train per-voice
checkpoints. Instead you supply a short reference audio clip (~6–15 s clean
speech of the target speaker) and Chatterbox conditions generation on it. The
runtime exposes three layers of control on top of that:

### 1. Voice descriptors (registry-friendly cloning)

`clone` freezes a reference audio path into a JSON voice descriptor compatible
with the ModoForge voice registry. Later `synthesize` calls re-load that
descriptor and pass the audio back to Chatterbox as `audio_prompt_path`.

```bash
modoforge-tts-chatterbox-runtime clone \
  --provider chatterbox \
  --model ResembleAI/chatterbox-multilingual \
  --device cuda \
  --reference-audio /abs/path/alice.wav \
  --voice-out /abs/path/voices/alice.json
```

### 2. Direct prompt cloning (no descriptor)

Skip the registry and clone directly from a clip by passing `--reference-audio`
to `synthesize`. This maps 1:1 to the upstream usage pattern:

```bash
modoforge-tts-chatterbox-runtime synthesize \
  --provider chatterbox \
  --model ResembleAI/chatterbox-multilingual \
  --device cuda \
  --text-file /abs/path/text.txt \
  --output /abs/path/alice.wav \
  --reference-audio /abs/path/alice.wav \
  --language zh
```

If no `--reference-audio` is given, Chatterbox falls back to its built-in
default voice (where the model supports it).

### 3. Voice customization knobs

Chatterbox does not implement text-only voice design and has no native
speech-rate parameter, so the framework-level `speed` option is intentionally
not forwarded to this runtime. Voice customization is done by combining a
reference clip with the controls below; the runtime CLI surfaces every
upstream `generate()` knob across the three model families:

| Capability                                     | Flag                                                                 | Models       |
| ---------------------------------------------- | -------------------------------------------------------------------- | ------------ |
| Zero-shot voice cloning (registry descriptor)  | `clone --reference-audio ... --voice-out`                            | all          |
| Zero-shot voice cloning (direct prompt)        | `synthesize --reference-audio ...`                                   | all          |
| Multilingual output                            | `--language <id>` (e.g. `en`, `zh`, `fr`, ...)                       | multilingual |
| Multilingual T3 checkpoint                     | `--multilingual-t3-model {v2,v3}`                                    | multilingual |
| Emotion / intensity                            | `--exaggeration <float>` (≈ `0.25–2.0`, neutral `0.5`)               | tts, mtl     |
| Style adherence / pacing                       | `--cfg-weight <float>` (`0.0–1.0`, lower = slower / less guided)     | tts, mtl     |
| Sampling temperature                           | `--temperature <float>`                                              | all          |
| Repetition control                             | `--repetition-penalty <float>` (≥ 1.0)                               | all          |
| Nucleus sampling                               | `--top-p <float>`                                                    | all          |
| Min-p sampling                                 | `--min-p <float>` (set `0` to disable)                               | tts, mtl     |
| Top-k sampling                                 | `--top-k <int>`                                                      | turbo        |
| Loudness normalization (-27 LUFS)              | `--norm-loudness` / `--no-norm-loudness`                             | turbo        |
| Reproducibility                                | `--seed <int>` (seeds `torch` + `torch.cuda` before generation)      | all          |
| Paralinguistic tags                            | embed in `--text-file`, e.g. `[laugh]`, `[chuckle]`, `[cough]`       | turbo        |
| Output sample rate override                    | `--sample-rate <int>` (defaults to model `sr`, typically 24 kHz)     | all          |

Notes:
- Chatterbox-Turbo natively ignores `cfg_weight`, `exaggeration`, and `min_p`
  — passing them is harmless (the runtime filters per-model) but they have no
  effect, which matches upstream behavior.
- For language transfer with `chatterbox-multilingual`, set `--cfg-weight 0`
  to suppress the reference clip's accent leaking into the target language.
- Pass `--multilingual-t3-model v3` to load the v3 multilingual checkpoint;
  omit the flag (or pass `v2`) to keep the upstream default.
- Every generated audio file embeds an inaudible Resemble PerTh watermark, as
  applied by upstream Chatterbox itself.

## CLI examples

### Multilingual cloning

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

### Turbo with paralinguistic tags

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

Where `text.txt` may include tags such as:

```
Hi there, Sarah here from MochaFone calling you back [chuckle], have you got
one minute to chat about the billing issue?
```

Model-specific arguments are filtered against the active Chatterbox
`generate()` signature before synthesis. This lets one command surface expose
the broadest Chatterbox controls while avoiding failures when a parameter only
exists on another Chatterbox model family.
