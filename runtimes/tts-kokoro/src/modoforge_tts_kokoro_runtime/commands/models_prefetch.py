"""``models prefetch`` subcommand for batch model downloads."""

from __future__ import annotations

import argparse

from modoforge_tts_kokoro_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_tts_kokoro_runtime.providers import get_tts_provider
from modoforge_tts_kokoro_runtime.runtime import RUNTIME
from modoforge_runtime_common.model_download_output import ModelDownloadReporter


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default="cpu",
        help="device hint for providers that need one (default: %(default)s)",
    )
    parser.add_argument(
        "--providers",
        default=None,
        help="comma-separated provider names; defaults to all known providers",
    )


def run(args: argparse.Namespace) -> int:
    provider_names = _parse_providers(args.providers)
    explicit = args.providers is not None
    total_models = sum(len(RUNTIME.model_ids("tts", name)) for name in provider_names)
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="prefetch",
        providers=provider_names,
        total=total_models,
        device=args.device,
    )
    reporter.header()
    completed = 0

    for provider_name in provider_names:
        meta = RUNTIME.provider_metadata("tts", provider_name)
        try:
            provider = get_tts_provider(provider_name)
            for model_meta in meta["supported_models"]:
                model = model_meta["id"]
                completed += 1
                span = reporter.start(
                    index=completed,
                    provider=provider_name,
                    model=model,
                    device=args.device,
                )
                provider.download_model(
                    model=model,
                    device=args.device,
                    progress=lambda message, span=span: reporter.progress(
                        span, message,
                    ),
                )
                reporter.done(span, "native torch checkpoint ready")
        except MissingDependencyError:
            if explicit:
                raise
            reporter.skip(provider_name, "provider extra is not installed")
    return 0


def _parse_providers(raw: str | None) -> list[str]:
    if raw is None:
        return list(RUNTIME.provider_names(kind="tts"))

    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise InvalidArgumentError("--providers must include at least one provider")

    supported = RUNTIME.provider_names(kind="tts")
    unknown = [name for name in names if name not in supported]
    if unknown:
        raise InvalidArgumentError(
            f"unknown provider(s): {unknown!r}; supported: {sorted(supported)}"
        )
    return names
