"""``models prefetch`` subcommand for batch model downloads."""

from __future__ import annotations

import argparse

from modoforge_tts_gpt_sovits_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    UnsupportedOperationError,
)
from modoforge_tts_gpt_sovits_runtime.providers import get_tts_provider
from modoforge_tts_gpt_sovits_runtime.runtime import RUNTIME
from modoforge_runtime_common.model_download_output import ModelDownloadReporter


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default=None,
                        help="execution device for which to prepare the models")
    parser.add_argument(
        "--providers",
        default=None,
        help=(
            "comma-separated provider names to prefetch; defaults to all "
            "known providers"
        ),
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
        try:
            provider = get_tts_provider(provider_name)
            for model in RUNTIME.model_ids("tts", provider_name):
                completed += 1
                span = reporter.start(
                    index=completed,
                    provider=provider_name,
                    model=model,
                    device=args.device,
                )
                provider.download_model(model=model, device=args.device)
                reporter.done(span)
        except UnsupportedOperationError as exc:
            reporter.skip(provider_name, str(exc))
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
