"""``models pull`` subcommand."""

from __future__ import annotations

import argparse

from modoforge_tts_voxcpm_runtime.errors import InvalidArgumentError
from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_tts_voxcpm_runtime.providers import get_tts_provider
from modoforge_tts_voxcpm_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_provider_identity_arguments(parser, RUNTIME)
    parser.add_argument("--model", required=True)


def run(args: argparse.Namespace) -> int:
    kind, provider_name = RUNTIME.resolve_provider(kind=args.kind, provider=args.provider)
    meta = RUNTIME.provider_metadata(kind, provider_name)
    supported_models = [model["id"] for model in meta["supported_models"]]
    if args.model not in supported_models:
        raise InvalidArgumentError(
            f"model {args.model!r} is not registered for provider {provider_name!r}; "
            f"supported: {supported_models}"
        )

    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="pull",
        providers=[provider_name],
        total=1,
    )
    reporter.header()
    span = reporter.start(index=1, provider=provider_name, model=args.model)
    get_tts_provider(provider_name).download_model(model=args.model)
    reporter.done(span, "local model ready")
    return 0