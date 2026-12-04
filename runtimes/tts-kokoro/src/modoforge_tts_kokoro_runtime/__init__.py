"""modoforge-tts-kokoro-runtime — standalone Kokoro-82M TTS runtime.

This package is intentionally isolated from the main ModoForge project:
it owns its own Kokoro + PyTorch dependencies and exposes them
only through an explicit CLI contract.

Kokoro is a lightweight native PyTorch TTS path. Inference runs on CPU,
CUDA, or Apple Silicon MPS through the upstream Kokoro implementation.
"""

__version__ = "0.1.0"
