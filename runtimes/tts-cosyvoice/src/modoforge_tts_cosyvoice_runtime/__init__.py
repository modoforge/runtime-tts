"""modoforge-tts-cosyvoice-runtime — standalone CosyVoice 2 TTS runtime.

This package is intentionally isolated from the main ModoForge project:
it owns its own heavy ML dependencies (torch, transformers, modelscope,
diffusers, ...) and exposes them only through an explicit CLI contract.

Only the CosyVoice 2 branch is supported. Older CosyVoice 1 weights and
their incompatible torch/transformers pin set are intentionally out of
scope.
"""

__version__ = "0.1.0"
