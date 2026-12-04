"""modoforge-tts-gpt-sovits-runtime — standalone GPT-SoVITS v4 TTS runtime.

This package is intentionally isolated from the main ModoForge project:
it owns its own heavy ML dependencies (torch, transformers,
pytorch-lightning, ...) and exposes them only through an explicit CLI
contract.

Only the GPT-SoVITS v4 branch is supported. v2 / v3 are intentionally out
of scope.
"""

__version__ = "0.1.0"
