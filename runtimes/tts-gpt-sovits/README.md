# tts-gpt-sovits runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone GPT-SoVITS v4 TTS runtime for the ModoForge project. Consumed
only through an explicit CLI contract.

## Highlights

- Pure CLI; no RPC, no HTTP, no JSON protocol.
- Every operational parameter is passed via explicit flags. The
  ``synthesize`` subcommand surfaces the full upstream
  ``GPT_SoVITS.TTS_infer_pack.TTS.run`` request contract (top-k, top-p,
  temperature, repetition penalty, batch size, text-split method,
  parallel inference, sample steps, …) plus a
  ``--inference-arg KEY=VALUE`` escape hatch for forward-compatibility.
- Heavy ML dependencies (`torch`, `transformers`, `pytorch-lightning`,
  `pyopenjtalk`, ...) live in this package only and never leak into the
  caller's environment.
- Two equivalent delivery forms: dedicated venv on the host, or Docker
  image.
- **Single supported branch: GPT-SoVITS v4.** v2 / v3 ckpt sets are
  intentionally out of scope — v4 is the official fix for the v3
  metallic artifacts and supersedes both. Hardware variants
  (`cpu` / `cuda` / `apple-silicon`) are managed via separate venv profiles;
  the CUDA wheel tag is selected with `--cuda <tag>`.

## Profiles

| Profile         | Backend                                      |
| --------------- | -------------------------------------------- |
| `cpu`           | CPU-only, slow but portable                  |
| `cuda`          | CUDA torch selected by `--cuda <tag>`        |
| `apple-silicon` | macOS arm64 torch / MPS                      |

```bash
runtimes/tts-gpt-sovits/scripts/install.sh cpu
runtimes/tts-gpt-sovits/scripts/install.sh cuda --cuda cu121
runtimes/tts-gpt-sovits/scripts/install.sh cuda --cuda cu124
runtimes/tts-gpt-sovits/scripts/install.sh apple-silicon
```

Each profile lives under
`~/.modoforge/runtimes/tts-gpt-sovits/<profile>/.venv` and is
independent of all other profiles.

`--cuda` follows the same convention as the other torch-based `tts-*`
runtimes. It selects the PyTorch wheel index before installing the runtime
extra. The default CUDA tag is `cu124`; pass `--cuda cu121` or another
supported PyTorch wheel tag when your driver/runtime stack requires it.

## Provider and models

| Provider     | Kind | Extras         | Notes                              |
| ------------ | ---- | -------------- | ---------------------------------- |
| `gpt-sovits` | TTS  | `[gpt-sovits]` | zero-shot clone, 48 kHz native     |

Supported model identifiers in this runtime:

| Provider     | Supported models   |
| ------------ | ------------------ |
| `gpt-sovits` | `gpt-sovits-v4`    |

## Provider/model capability matrix

| Model | Voice presets | Emotion/style presets | Language presets | Runtime knobs |
| ----- | ------------- | --------------------- | ---------------- | ------------- |
| `gpt-sovits-v4` | No built-in fixed voice list. A voice is the explicit tuple `--gpt-model`, `--sovits-model`, `--reference-audio`, `--reference-text-file`, `--reference-language`; `clone` stores this tuple as a JSON descriptor. Optional `--prompt-cache-dir` materializes `reference.wav`, `reference.txt` and `modoforge_voice_cache.json`. | No named emotion enum. Emotion/prosody is controlled by the reference audio/text and by swapping fine-tuned GPT / SoVITS checkpoints. | Public language aliases: `zh`, `en`, `ja`, `ko`, `yue`, `auto`, `auto_yue`. Upstream pass-through codes: `all_zh`, `all_ja`, `all_ko`, `all_yue`. Both `--reference-language` and `--target-language` are required. | Text split: `--text-split-method cut0|cut1|cut2|cut3|cut4|cut5`. Sampling: `--top-k`, `--top-p`, `--temperature`, `--repetition-penalty`, `--seed`. Batch/latency: `--batch-size`, `--batch-threshold`, `--split-bucket/--no-split-bucket`, `--parallel-infer/--no-parallel-infer`. Timing/audio: `--speed`, `--fragment-interval`, `--sample-steps` (4/8/16/32), `--sample-rate`. Precision/compat: `--fp16/--no-fp16`, `--inference-arg KEY=VALUE`. |

## Dependencies

The optional-dependency set in [pyproject.toml](pyproject.toml) is
aligned with the upstream GPT-SoVITS v4 / v2Pro `requirements.txt`
(torch 2.3–2.7, transformers 4.40–4.54, peft, pytorch-lightning, jieba /
jieba-fast, g2pw, pyopenjtalk, split-lang, fast-langdetect,
x-transformers, rotary-embedding-torch, onnxruntime, …). Re-resolve the
profile venv after pulling new upstream commits to track the latest
upper bounds.

## Voice, style and cloning

GPT-SoVITS is a **zero-shot** TTS engine: a "voice" is fully described
by a 4-tuple

```text
(GPT  ckpt s1*.ckpt, SoVITS ckpt s2G*.pth, reference_audio.wav, reference_text)
```

No upfront training or speaker enrolment is required. Each component
has a different role in shaping the cloned voice:

| Component              | Role                                                     | How to customize                                                     |
| ---------------------- | -------------------------------------------------------- | -------------------------------------------------------------------- |
| `--gpt-model`          | T2S (text → semantic tokens) prosody / pacing model      | swap to a different `s1*.ckpt` (pretrained or fine-tuned per speaker) |
| `--sovits-model`       | VITS / vocoder timbre + acoustic model                   | swap to a different `s2G*.pth` (pretrained or fine-tuned per speaker) |
| `--reference-audio`    | 3–10 s clean sample driving timbre, prosody and emotion  | provide any clean sample of the target speaker                       |
| `--reference-text-file`| Transcript of the reference audio (no normalization)     | exact transcript improves prosody alignment                          |
| `--reference-language` | Language of the prompt; controls G2P pipeline            | `zh` / `en` / `ja` / `ko` / `yue` / `auto` / `auto_yue`              |

### `clone` workflow (freezing a voice profile)

`modoforge-tts-gpt-sovits-runtime clone` does **not** train anything — it
freezes the 4-tuple plus optional metadata into an opaque JSON voice
descriptor that the caller stores in its own voice registry. The same
descriptor is later replayed on every `synthesize` call.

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

When `--prompt-cache-dir` is supplied, the runtime copies the reference
audio + transcript into the directory and writes a
``modoforge_voice_cache.json`` manifest (``schema_version=1``,
``cache_status="unmaterialized"``, plus the GPT/SoVITS ckpt fingerprints
under ``extra_identity``). Subsequent `synthesize` calls can pass
`--prompt-cache-dir` to read the cached reference back without
re-resolving paths.

### Bringing your own fine-tuned weights

If you fine-tune the upstream GPT-SoVITS trainer for a specific speaker,
just point `--gpt-model` and `--sovits-model` at the resulting
`s1*.ckpt` / `s2G*.pth` files. The runtime auto-detects the model
version (`v1` / `v2` / `v2Pro` / `v2ProPlus` / `v3` / `v4`) from the
SoVITS checkpoint and routes through the matching vocoder path.

## Model sources, weights and cache

GPT-SoVITS upstream is not on PyPI. `scripts/install.sh` clones the source
tree automatically when it is missing. The v4 pretrained bundle must still be
staged locally:

```text
<install_root>/third_party/GPT-SoVITS/        # https://github.com/RVC-Boss/GPT-SoVITS
$MODOFORGE_MODELS_DIR/tts_gpt_sovits/pretrained/  # cnhubert, chinese-roberta-wwm-ext-large, vocoder, ...
$MODOFORGE_MODELS_DIR/tts_gpt_sovits/v4/          # your trained / downloaded v4 ckpts
```

If GitHub is blocked or slow, set `MODOFORGE_GITHUB_MIRROR` to route the
clone through a mirror, for example:

```bash
MODOFORGE_GITHUB_MIRROR=https://gh-proxy.com/ \
  runtimes/tts-gpt-sovits/scripts/install.sh cuda --cuda cu124
```

The v4 pretrained bundle layout follows the upstream `pretrained_models`
directory exactly. The runtime sets `GPT_SOVITS_PRETRAINED_DIR` so the
upstream config (`GPT_SoVITS/configs/tts_infer.yaml`) resolves the right
weights without any code patching.

`models pull` deliberately raises `UnsupportedOperationError` for this
runtime: the upstream weight download flow is not reducible to a single
ModelScope/HF call. Use the official prepare script and copy the
resulting bundle into `$MODOFORGE_MODELS_DIR/tts_gpt_sovits/pretrained`.

## CLI reference

### Minimal `synthesize`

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

### Full GPT-SoVITS-specific knobs

All flags below mirror the upstream `TTS.run(inputs)` request schema and
default to the upstream defaults when omitted:

| Flag                         | Default | Upstream key                | Notes                                           |
| ---------------------------- | ------- | --------------------------- | ----------------------------------------------- |
| `--text-split-method`        | `cut0`  | `text_split_method`         | `cut0`/`cut1`/`cut2`/`cut3`/`cut4`/`cut5`        |
| `--top-k`                    | `15`    | `top_k`                     | GPT sampling                                     |
| `--top-p`                    | `1.0`   | `top_p`                     | GPT sampling                                     |
| `--temperature`              | `1.0`   | `temperature`               | GPT sampling                                     |
| `--repetition-penalty`       | `1.35`  | `repetition_penalty`        | T2S repetition penalty                           |
| `--batch-size`               | `1`     | `batch_size`                | parallel inference batch size                    |
| `--batch-threshold`          | `0.75`  | `batch_threshold`           | batch-split threshold                            |
| `--split-bucket / --no-…`    | on      | `split_bucket`              | enable/disable batch bucketing                   |
| `--speed`             | `1.0`   | `speed_factor`              | output speed multiplier                          |
| `--fragment-interval`        | `0.3`   | `fragment_interval`         | inter-fragment silence (s)                       |
| `--seed`                     | `-1`    | `seed`                      | `-1` = random                                    |
| `--parallel-infer / --no-…`  | on      | `parallel_infer`            | parallel inference path                          |
| `--sample-steps`             | unset   | `sample_steps`              | v4: 4/8/16/32                                    |
| `--fp16 / --no-fp16`   | auto    | `TTS_Config.is_half`        | default: fp16 on cuda, fp32 elsewhere            |
| `--prompt-cache-dir DIR`     | none    | (runtime feature)           | reuse a materialized voice cache directory       |
| `--inference-arg KEY=VALUE`  | none    | merged into `inputs`        | repeatable JSON-typed pass-through escape hatch  |

Example with full customization:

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

### Other subcommands

```bash
modoforge-tts-gpt-sovits-runtime clone        # freeze a zero-shot voice profile
modoforge-tts-gpt-sovits-runtime doctor       # health-check the runtime
modoforge-tts-gpt-sovits-runtime providers list
modoforge-tts-gpt-sovits-runtime models pull  # NOT supported: see above
```

## License notes

GPT-SoVITS itself is MIT, but parts of its dependency tree (notably
`pyopenjtalk` for Japanese phonemisation) carry their own licenses;
review the upstream `requirements.txt` before redistributing. Voice
cloning of real people requires explicit consent from the speaker.
