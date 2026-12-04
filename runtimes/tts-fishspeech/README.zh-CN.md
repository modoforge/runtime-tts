# tts-fishspeech runtime

[English](README.md)

## 概览

这是面向 ModoForge 的独立 [Fish Speech](https://github.com/fishaudio/fish-speech)（又名 **OpenAudio S1 / S1-mini**）TTS runtime。它提供高质量多语言 zero-shot voice cloning，并暴露一个稳定 CLI surface，尽量镜像 fish-speech 的 `ServeTTSRequest` schema。

## Profiles

| Profile | 后端 |
| ------- | ---- |
| `cpu`   | CPU torch |
| `cuda`  | CUDA torch（`--cuda <tag>`） |

```bash
runtimes/tts-fishspeech/scripts/install.sh cpu
runtimes/tts-fishspeech/scripts/install.sh cuda --cuda cu128
```

> `fish-speech` 本身未发布到 PyPI。`[fishspeech]` extra 会从 `git+https://github.com/fishaudio/fish-speech.git@e5e292632cb1` 直接安装，以保证构建可复现。

CUDA profile 跟随上游 fish-speech 2.x：它 pin 到 `torch==2.8.0`。默认使用 `cu128`，也允许 `cu126` / `cu129`；`cu124`、`cu121`、`cu118` 等旧标签没有 torch 2.8 wheel。

上游 fish-speech 依赖 PyAudio；在 Linux/macOS 上，PyAudio 构建 wheel 时需要 PortAudio 头文件。请先安装系统包：Debian/Ubuntu 使用 `sudo apt-get install -y portaudio19-dev`，RHEL/Fedora 使用 `sudo dnf install -y portaudio-devel`，macOS 使用 `brew install portaudio pkg-config`。

## Provider and models

Provider: `fishspeech`。

### 支持的模型

| Model | 状态 | 说明 |
| ----- | ---- | ---- |
| `fishaudio/openaudio-s1-mini` | recommended | 最新 OpenAudio S1-mini release；默认模型。 |
| `fishaudio/fish-speech-1.5` | supported | 上一代高质量模型。 |
| `fishaudio/s1-mini` | supported | S1-mini preview snapshot。 |

拉取权重到 runtime 模型缓存：

```bash
modoforge-tts-fishspeech-runtime models pull \
  --provider fishspeech \
  --model fishaudio/openaudio-s1-mini \
  --device cpu
```

snapshot 会下载到 `$MODOFORGE_MODELS_DIR/tts_fishspeech/<model_basename>/`，并且必须包含 `codec.pth`（DAC decoder）以及 LLaMA-style text-to-semantic checkpoint。

## Provider/model capability matrix

| Model | 声音预设 | 情绪/风格预设 | 语言/生成预设 | Runtime 参数 |
| ----- | -------- | -------------- | -------------- | ------------ |
| `fishaudio/openaudio-s1-mini` | runtime 不内置固定 voice list。可使用 `--reference-audio` + `--reference-text-file`，或预先注册的上游 `--reference-id`；`clone` 会写 JSON descriptor。 | 无命名情绪枚举。风格来自参考声音。 | 模型支持多语言文本。 | `--reference-id`、`--max-new-tokens`（上游默认 `1024`）、`--chunk-length`（`100`–`1000`，默认 `200`）、`--top-p`（`0.1`–`1.0`，默认 `0.8`）、`--repetition-penalty`（`0.9`–`2.0`，默认 `1.1`）、`--temperature`（`0.1`–`1.0`，默认 `0.8`）、`--seed`、`--use-memory-cache on|off`、`--normalize/--no-normalize`、`--compile`、`--fp16`、`--decoder-config-name`。 |
| `fishaudio/fish-speech-1.5` | 同样支持 reference-audio / `--reference-id` 声音入口。 | 同上：无 provider 情绪枚举，风格来自参考声音。 | 多语言模型。 | 同上。 |
| `fishaudio/s1-mini` | 同样支持 reference-audio / `--reference-id` 声音入口。 | 同上：无 provider 情绪枚举，风格来自参考声音。 | 多语言模型。 | 同上。 |

## Voice, style and cloning

Fish Speech 是 zero-shot voice cloning 引擎。runtime 在同一个 CLI 上提供三种互补入口：

| Surface | 适用场景 | 必需输入 |
| ------- | -------- | -------- |
| Zero-shot reference | 不使用 registry 状态，直接合成 | `--reference-audio` + `--reference-text-file` |
| Frozen descriptor | ModoForge voice registry 可移植性 | `clone --reference-audio ... --reference-text-file ... --voice-out ...` |
| Pre-registered library | 上游 Fish Speech reference store | `--reference-id <id>` |

### 1. Zero-shot reference（音频 + 转录）

每次 `synthesize` 都传入短参考音频与其转录：

```bash
modoforge-tts-fishspeech-runtime synthesize \
  --provider fishspeech \
  --model fishaudio/openaudio-s1-mini \
  --device cuda \
  --text-file /abs/path/script.txt \
  --output   /abs/path/out.wav \
  --reference-audio     /abs/path/speaker.wav \
  --reference-text-file /abs/path/speaker.txt
```

参考音频字节会作为 `ServeReferenceAudio(audio=..., text=...)` 放入 `ServeTTSRequest.references`，这是上游 zero-shot cloning 路径。

### 2. Frozen voice profile（`clone` 子命令）

将 `(reference_audio, reference_text)` 固定成小型 JSON descriptor，供其他 ModoForge stage 通过 ID 引用：

```bash
modoforge-tts-fishspeech-runtime clone \
  --provider fishspeech \
  --model fishaudio/openaudio-s1-mini \
  --device cuda \
  --reference-audio     /abs/path/speaker.wav \
  --reference-text-file /abs/path/speaker.txt \
  --voice-out           /abs/path/voices/alice.json
```

descriptor 会记录绝对参考音频路径、转录、模型 ID 和生成的 `voice_id`。应用层消费该 descriptor，从而在后续合成时无需再次上传参考。

### 3. 预注册 reference voice library（`--reference-id`）

Fish Speech 自带 `ReferenceLoader`，可在磁盘持久化命名声音，并在推理时按 ID 查询（上游 HTTP server 中对应 `/v1/references/add`、`/v1/references/list`、`/v1/references/delete`）。声音加入库后，runtime 可直接使用：

```bash
modoforge-tts-fishspeech-runtime synthesize \
  --provider fishspeech \
  --model fishaudio/openaudio-s1-mini \
  --device cuda \
  --text-file /abs/path/script.txt \
  --output   /abs/path/out.wav \
  --reference-id alice
```

`--reference-id` 与 `--reference-audio` + `--reference-text-file` 互为替代机制：二者至少提供一种。

可直接通过 runtime 管理原生 reference library：

```bash
modoforge-tts-fishspeech-runtime voices register \
  --provider fishspeech \
  --reference-id alice \
  --reference-audio /abs/path/alice.wav \
  --reference-text-file /abs/path/alice.txt

modoforge-tts-fishspeech-runtime voices list --provider fishspeech
modoforge-tts-fishspeech-runtime voices delete \
  --provider fishspeech \
  --reference-id alice
```

### 4. 原生 multi-speaker segment batch

对话类输入使用 `synthesize-segments`。每个 segment 使用 Fish Speech 原生 reference voice（`reference_id`）或独立 reference prompt；runtime 只输出逐段 wav 和结果 manifest，不做混音或 mux：

```json
{
  "segments": [
    {"id": "s1", "text": "Hello Alice.", "reference_id": "alice"},
    {"id": "s2", "text": "Hi Bob.", "reference_id": "bob"}
  ]
}
```

```bash
modoforge-tts-fishspeech-runtime synthesize-segments \
  --provider fishspeech \
  --model fishaudio/openaudio-s1-mini \
  --device cuda \
  --input-json /abs/dialogue.json \
  --output-dir /abs/dialogue-wavs \
  --output-json /abs/dialogue-result.json
```

## CLI reference

通用参数：

| Argument | 说明 |
| -------- | ---- |
| `--provider` | 固定为 `fishspeech`。 |
| `--model` | Hugging Face repo ID，见“支持的模型”。 |
| `--device` | `cpu`、`cuda`、`mps` 或 `auto`。 |
| `--text-file` | UTF-8 待合成文本的绝对路径。 |
| `--output` | 输出 WAV 的绝对路径。 |
| `--reference-audio` | prompt audio 绝对路径（zero-shot cloning）。 |
| `--reference-text-file` | prompt audio 的转录文本绝对路径。 |

Fish-Speech 专属参数，会转发给上游 `ServeTTSRequest` / `TTSInferenceEngine`：

| Argument | 转发到 | 说明 |
| -------- | ------ | ---- |
| `--reference-id` | `ServeTTSRequest.reference_id` | 磁盘 reference library 中的命名声音。 |
| `--max-new-tokens` | `ServeTTSRequest.max_new_tokens` | 生成 semantic tokens 上限（默认 `1024`）。 |
| `--chunk-length` | `ServeTTSRequest.chunk_length` | 迭代解码 chunk token 大小，`100`–`1000`。 |
| `--top-p` | `ServeTTSRequest.top_p` | nucleus sampling cutoff，`0.1`–`1.0`，默认 `0.8`。 |
| `--repetition-penalty` | `ServeTTSRequest.repetition_penalty` | 重复惩罚，`0.9`–`2.0`，默认 `1.1`。 |
| `--temperature` | `ServeTTSRequest.temperature` | 采样温度，`0.1`–`1.0`，默认 `0.8`。 |
| `--seed` | `ServeTTSRequest.seed` | 可复现种子。 |
| `--use-memory-cache` | `ServeTTSRequest.use_memory_cache` | `on` / `off`，复用缓存 prompt embedding。 |
| `--normalize` / `--no-normalize` | `ServeTTSRequest.normalize` | 英文/中文文本规范化，默认开启。 |
| `--compile` | `TTSInferenceEngine(compile=)` | 开启 `torch.compile`；首次调用更慢，后续更快。 |
| `--fp16` | precision selector | 使用 fp16 而不是 bf16，适合不支持 bf16 的 GPU。 |
| `--decoder-config-name` | `load_decoder_model(config_name=)` | DAC codec 的 Hydra config 名，默认 `modded_dac_vq`。 |

专属参数示例：

```bash
modoforge-tts-fishspeech-runtime synthesize \
  --provider fishspeech \
  --model fishaudio/openaudio-s1-mini \
  --device cuda \
  --text-file /abs/path/script.txt \
  --output   /abs/path/out.wav \
  --reference-audio     /abs/path/speaker.wav \
  --reference-text-file /abs/path/speaker.txt \
  --temperature 0.7 \
  --top-p 0.7 \
  --repetition-penalty 1.2 \
  --chunk-length 200 \
  --max-new-tokens 1024 \
  --seed 42 \
  --use-memory-cache on \
  --no-normalize \
  --compile --fp16
```

## Appendix: implementation notes

provider 会镜像上游 `tools/run_webui.py` 与 `tools/server/model_manager.py` 的加载流程：

1. `launch_thread_safe_queue(checkpoint_path=<model_dir>, device, precision, compile)` 启动 LLaMA text-to-semantic worker。
2. `load_model(config_name="modded_dac_vq", checkpoint_path=<model_dir>/codec.pth, device)` 加载 DAC codec。
3. `TTSInferenceEngine(llama_queue, decoder_model, precision, compile)` 将二者封装，runtime 消费 `engine.inference(ServeTTSRequest(...))` 直到产出 `final` chunk。

进程内第一次 `synthesize` 会支付模型加载成本；之后会复用按 `(model_dir, device, precision, compile, decoder_config)` 缓存的 `(engine, sample_rate)` tuple。
