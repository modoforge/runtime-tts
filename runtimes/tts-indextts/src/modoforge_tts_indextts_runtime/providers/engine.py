"""IndexTTS / IndexTTS-2 provider.

Supports the two upstream entry points:

* ``indextts.infer.IndexTTS`` — IndexTTS-1.5 (legacy)
* ``indextts.infer_v2.IndexTTS2`` — IndexTTS-2 (zero-shot voice cloning with
  emotion / duration control)

Selection is driven by the ``--model`` argument: any model whose
local-directory name (case-insensitive) contains ``indextts-2`` or
``indextts2`` is treated as IndexTTS-2; everything else falls back to the
1.5 / 1.0 entry point.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_runtime_protocol.commands import MODELS_PULL

from modoforge_tts_indextts_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_tts_indextts_runtime.providers.base import TTSRuntimeProvider
from modoforge_tts_indextts_runtime.runtime import indextts_model_dir

# ── Init kwargs accepted by the engine constructors ────────────────────
_V1_INIT_KEYS = {"use_fp16", "use_cuda_kernel"}
_V2_INIT_KEYS = {
    "use_fp16",
    "use_cuda_kernel",
    "use_deepspeed",
    "use_accel",
    "use_torch_compile",
}

# ── Generation kwargs popped out of `**generation_kwargs` by upstream ──
_GENERATION_KEYS = {
    "do_sample",
    "top_p",
    "top_k",
    "temperature",
    "length_penalty",
    "num_beams",
    "repetition_penalty",
    "max_mel_tokens",
}

# ── V2-only inference kwargs (named on `IndexTTS2.infer`) ──────────────
_V2_INFER_KEYS = {
    "emo_audio_prompt",
    "emo_alpha",
    "emo_vector",
    "use_emo_text",
    "emo_text",
    "use_random",
    "interval_silence",
    "max_text_tokens_per_segment",
    "verbose",
}

# ── V1-only inference kwargs ───────────────────────────────────────────
_V1_INFER_KEYS = {"verbose", "max_text_tokens_per_segment"}


class IndexTTSProvider(TTSRuntimeProvider):
    name = "indextts"

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._is_v2: bool | None = None

    def preload(
        self,
        *,
        model: str,
        device: str,
        load_options: dict[str, Any],
    ) -> None:
        local_dir = self._resolve_model_dir(model)
        self._is_v2 = self._is_v2_model(model, local_dir)
        self._engine = self._load_engine(
            local_dir=local_dir,
            device=device,
            is_v2=self._is_v2,
            options=dict(load_options),
        )

    # ----------------------------------------------------------------- API

    def synthesize(
        self,
        *,
        text: str,
        output: Path,
        reference_audio: Path | None,
        emotion: str | None,
        engine_options: dict[str, Any] | None = None,
    ) -> None:
        if not text:
            raise InvalidArgumentError("text must not be empty")
        if reference_audio is None:
            raise InvalidArgumentError(
                "indextts synthesize requires --reference-audio"
            )
        options = dict(engine_options or {})
        if options.pop("no_do_sample", False):
            options["do_sample"] = False
        load_keys = _V1_INIT_KEYS | _V2_INIT_KEYS
        leaked = sorted(key for key in load_keys if key in options)
        if leaked:
            raise InvalidArgumentError(
                f"startup load option(s) are not valid for synthesize: {leaked}"
            )

        # `--emotion` from the generic CLI maps onto IndexTTS-2's text-driven
        # emotion guidance unless the caller has already supplied a more
        # specific control (audio prompt or 8-D vector).
        if emotion and not any(
            k in options for k in ("emo_text", "emo_audio_prompt", "emo_vector")
        ):
            options.setdefault("use_emo_text", True)
            options["emo_text"] = emotion

        engine, is_v2 = self._require_engine()

        # IndexTTS writes the wav directly via `output_path`.
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            output.unlink()

        try:
            if is_v2:
                self._infer_v2(engine, reference_audio, text, output, options)
            else:
                self._infer_v1(engine, reference_audio, text, output, options)
        except Exception as exc:  # noqa: BLE001
            raise ProviderExecutionError(f"indextts failed: {exc}") from exc

        if not output.is_file():
            raise ProviderExecutionError(f"indextts did not produce {output}")

    def health_check(self) -> tuple[bool, str]:
        try:
            import indextts  # type: ignore  # noqa: F401
        except ImportError as exc:
            return False, f"indextts not importable: {exc}"
        return True, "indextts available"

    def download_model(self, *, model: str) -> None:
        try:
            from modelscope import snapshot_download as ms_download  # type: ignore
        except ImportError as exc:
            raise MissingDependencyError(
                "modelscope is not installed; install with extras [indextts]"
            ) from exc
        target = indextts_model_dir(model)
        ms_download(model, local_dir=str(target))

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _is_v2_model(model: str, local_dir: Path) -> bool:
        token = (model + " " + local_dir.name).lower()
        return "indextts-2" in token or "indextts2" in token

    @staticmethod
    def _resolve_model_dir(model: str) -> Path:
        local_dir = indextts_model_dir(model)
        if not local_dir.is_dir() or not any(local_dir.iterdir()):
            raise InvalidArgumentError(
                f"indextts weights not found under {local_dir}; "
                f"run `{' '.join(MODELS_PULL.argv(provider='indextts', model=model))}`"
            )
        return local_dir

    def _load_engine(
        self,
        *,
        local_dir: Path,
        device: str,
        is_v2: bool,
        options: dict[str, Any],
    ):
        if is_v2:
            try:
                from indextts.infer_v2 import IndexTTS2  # type: ignore
            except ImportError as exc:
                raise MissingDependencyError(
                    "indextts.infer_v2 is not importable; install with extras [indextts]"
                ) from exc
            allowed = _V2_INIT_KEYS
            engine_cls = IndexTTS2
        else:
            try:
                from indextts.infer import IndexTTS  # type: ignore
            except ImportError as exc:
                raise MissingDependencyError(
                    "indextts.infer is not importable; install with extras [indextts]"
                ) from exc
            allowed = _V1_INIT_KEYS
            engine_cls = IndexTTS

        init_kwargs = {k: options[k] for k in allowed if k in options}
        cfg_path = local_dir / "config.yaml"
        if not cfg_path.is_file():
            raise InvalidArgumentError(
                f"missing config.yaml under {local_dir}; "
                f"the IndexTTS checkpoint appears incomplete."
            )

        engine = engine_cls(
            cfg_path=str(cfg_path),
            model_dir=str(local_dir),
            device=device,
            **init_kwargs,
        )
        return engine

    def _require_engine(self) -> tuple[Any, bool]:
        if self._engine is None or self._is_v2 is None:
            raise ProviderExecutionError("IndexTTSProvider.preload() was not called")
        return self._engine, self._is_v2

    @staticmethod
    def _split_kwargs(options: dict[str, Any], allowed_infer: set[str]) -> tuple[dict, dict]:
        infer_kwargs: dict[str, Any] = {}
        gen_kwargs: dict[str, Any] = {}
        for key, value in options.items():
            if key in allowed_infer:
                infer_kwargs[key] = value
            elif key in _GENERATION_KEYS:
                gen_kwargs[key] = value
        return infer_kwargs, gen_kwargs

    def _infer_v1(self, engine, reference_audio: Path, text: str,
                  output: Path, options: dict[str, Any]) -> None:
        infer_kwargs, gen_kwargs = self._split_kwargs(options, _V1_INFER_KEYS)
        engine.infer(
            audio_prompt=str(reference_audio),
            text=text,
            output_path=str(output),
            **infer_kwargs,
            **gen_kwargs,
        )

    def _infer_v2(self, engine, reference_audio: Path, text: str,
                  output: Path, options: dict[str, Any]) -> None:
        infer_kwargs, gen_kwargs = self._split_kwargs(options, _V2_INFER_KEYS)
        engine.infer(
            spk_audio_prompt=str(reference_audio),
            text=text,
            output_path=str(output),
            **infer_kwargs,
            **gen_kwargs,
        )
