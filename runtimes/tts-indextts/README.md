# tts-indextts runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone IndexTTS / IndexTTS-2 runtime for ModoForge — exposes
[bilibili / IndexTTS](https://github.com/index-tts/index-tts) as a CLI-driven
TTS provider with first-class support for **zero-shot voice cloning** and
**emotion / duration control**.

## Profiles

| Profile | Backend                       |
| ------- | ----------------------------- |
| `cpu`   | CPU torch                     |
| `cuda`  | CUDA torch (`--cuda <tag>`)   |

```bash
runtimes/tts-indextts/scripts/install.sh cpu
runtimes/tts-indextts/scripts/install.sh cuda --cuda cu128
```

The install script provisions an isolated venv and pulls IndexTTS
directly from upstream (`indextts @ git+https://github.com/index-tts/index-tts.git@b5bd6579e3b1`),
which itself pins `torch==2.8.*` / `transformers==4.52.1`.
It requires Python 3.10 or 3.11 because upstream currently pins
`numba==0.58.1`, which rejects Python 3.12+ during installation.

## Provider and models

Provider: `indextts`.

### Supported models

| Model | Engine | Status |
| ----- | ------ | ------ |
| `IndexTeam/IndexTTS`     | `indextts.infer.IndexTTS`    | supported (legacy) |
| `IndexTeam/IndexTTS-1.5` | `indextts.infer.IndexTTS`    | supported          |
| `IndexTeam/IndexTTS-2`   | `indextts.infer_v2.IndexTTS2`| supported (recommended) |

The runtime auto-selects the V2 entry point whenever the resolved model
directory name contains `indextts-2` / `indextts2` (case-insensitive); all
other models fall back to the V1.5 entry point.

```bash
modoforge-tts-indextts-runtime models pull \
    --provider indextts \
    --model IndexTeam/IndexTTS-2 \
    --device cpu
```

## Provider/model capability matrix

| Model | Voice presets | Emotion/style presets | Language / duration presets | Runtime knobs |
| ----- | ------------- | --------------------- | --------------------------- | ------------- |
| `IndexTeam/IndexTTS-1.5` | No fixed voice list. Requires zero-shot `--reference-audio`; `clone` stores a JSON descriptor with the reference path. | No decoupled emotion controls in the V1 engine. Generic `--emotion` is accepted by the CLI but only maps to V2 emotion text when a V2 model is selected. | Chinese-oriented (`zh` capability in manifest). | Init: `--fp16`, `--use-cuda-kernel`. Inference/generation: `--max-text-tokens-per-segment`, `--top-p`, `--top-k`, `--temperature`, `--length-penalty`, `--num-beams`, `--repetition-penalty`, `--max-mel-tokens` (V1 default cap `600`), `--no-do-sample`, `--verbose`. |
| `IndexTeam/IndexTTS-2` | No fixed voice list. Requires speaker prompt `--reference-audio`; `clone` stores a reusable JSON descriptor. | V2-only decoupled emotion controls. Pick at most one primary source: `--emo-audio-prompt` + `--emo-alpha`, `--emo-vector`, or `--use-emo-text` / `--emo-text`; `--emotion <text>` is an alias for text emotion when no other emotion source is supplied. Emotion vector dimensions are `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`, each in `[0,1]`. `--use-random` enables stochastic emotion sampling. | Chinese-oriented (`zh` capability in manifest). Duration/spacing control: `--interval-silence` in ms (default `200`), `--max-text-tokens-per-segment`, `--max-mel-tokens` (V2 default cap `1500`). | Init: `--fp16`, `--use-cuda-kernel`, `--use-deepspeed`, `--use-accel`, `--use-torch-compile`. Generation: `--top-p`, `--top-k`, `--temperature`, `--length-penalty`, `--num-beams`, `--repetition-penalty`, `--no-do-sample`, `--verbose`. |
| `IndexTeam/IndexTTS` | Legacy-compatible V1 model id when a matching local snapshot exists. | Same as V1.5. | Same as V1.5. | Same as V1.5. |

## Voice, style and cloning

IndexTTS is a **zero-shot** TTS system: there is no traditional speaker
codebook; every synthesis call is conditioned on a short reference clip.

* **Speaker voice clone** — pass `--reference-audio /abs/path/to/spk.wav`
  on `synthesize`. 5–15 s of clean, single-speaker audio works best;
  longer prompts are auto-truncated to 15 s.
* **Voice profile freeze** — `clone` writes a JSON descriptor pinning the
  reference clip so it can be re-used as a stable "voice id" by upstream tools:

  ```bash
  modoforge-tts-indextts-runtime clone \
      --provider indextts --model IndexTeam/IndexTTS-2 --device cpu \
      --reference-audio /abs/spk.wav \
      --voice-out /abs/voices/alice.json
  ```

* **Emotion-decoupled cloning (V2 only)** — IndexTTS-2 separates
  *speaker timbre* from *emotional expression*. You can keep the speaker
  prompt fixed and steer emotion via:

  | Control | CLI flag | Notes |
  | ------- | -------- | ----- |
  | Reference audio | `--emo-audio-prompt /abs/emo.wav` + `--emo-alpha 0.0..1.0` | Default `emo_alpha=1.0`. |
  | 8-D vector      | `--emo-vector "h,a,s,af,d,m,sup,c"` | Order: `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`, each in `[0,1]`. |
  | Free-form text  | `--emo-text "你吓死我了！"` (implies `--use-emo-text`) | `--emo-alpha ~0.6` recommended. |
  | Random sampling | `--use-random` | Higher diversity, lower cloning fidelity. |

  Pick **at most one** of audio / vector / text. The generic
  `--emotion <text>` flag is a convenience alias that maps onto
  `use_emo_text=True` + `emo_text=<text>` when no other control is set.

## CLI reference

The `synthesize` subcommand accepts the standard ModoForge TTS arguments
(`--provider`, `--model`, `--device`, `--text-file`, `--output`,
`--reference-audio`, `--emotion`) **plus** the following IndexTTS-specific
knobs, organised in three argparse groups:

### Engine init (constructor flags)

| Flag | Forwarded to | Applies to |
| ---- | ------------ | ---------- |
| `--fp16` | `use_fp16=True` | V1 / V2 (CUDA) |
| `--use-cuda-kernel` | `use_cuda_kernel=True` | V1 / V2 (CUDA) |
| `--use-deepspeed` | `use_deepspeed=True` | V2 |
| `--use-accel` | `use_accel=True` | V2 |
| `--use-torch-compile` | `use_torch_compile=True` | V2 |

### Emotion / voice control (V2)

`--emo-audio-prompt`, `--emo-alpha`, `--emo-vector`,
`--use-emo-text`, `--emo-text`, `--use-random`,
`--interval-silence` (ms between segments).

### GPT decoder kwargs

Forwarded as `**generation_kwargs` to the autoregressive decoder:

`--max-text-tokens-per-segment`, `--top-p`, `--top-k`, `--temperature`,
`--length-penalty`, `--num-beams`, `--repetition-penalty`,
`--max-mel-tokens`, `--no-do-sample`, `--verbose`.

### Examples

Zero-shot clone with IndexTTS-2:

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-2 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --text-file /abs/text.txt --output /abs/out.wav \
    --fp16 --use-torch-compile \
    --max-text-tokens-per-segment 120 --temperature 0.8
```

Clone + emotion vector ("80 % sad"):

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-2 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --emo-vector "0,0,0.8,0,0,0,0,0" \
    --text-file /abs/text.txt --output /abs/out.wav
```

Clone + text-driven emotion:

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-2 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --emo-text "你吓死我了！你是鬼吗？" --emo-alpha 0.6 \
    --text-file /abs/text.txt --output /abs/out.wav
```

Legacy IndexTTS-1.5:

```bash
modoforge-tts-indextts-runtime synthesize \
    --provider indextts --model IndexTeam/IndexTTS-1.5 --device cuda:0 \
    --reference-audio /abs/spk.wav \
    --text-file /abs/text.txt --output /abs/out.wav \
    --max-text-tokens-per-segment 120 --max-mel-tokens 600
```
