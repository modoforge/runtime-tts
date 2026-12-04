"""``models prefetch`` subcommand."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter
from modoforge_tts_voxcpm_runtime.providers import get_tts_provider
from modoforge_tts_voxcpm_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_provider_identity_arguments(parser, RUNTIME)
    parser.add_argument("--model", action="append", default=[], help="model id to prefetch; repeatable")
    parser.add_argument("--all", action="store_true", help="prefetch all registered provider models")


def run(args: argparse.Namespace) -> int:
    kind, provider_name = RUNTIME.resolve_provider(kind=args.kind, provider=args.provider)
    meta = RUNTIME.provider_metadata(kind, provider_name)
    models = list(args.model)
    if args.all:
        models = [model["id"] for model in meta["supported_models"]]
    if not models:
        default_model = meta.get("default_model")
        if isinstance(default_model, str):
            models = [default_model]
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="prefetch",
        providers=[provider_name],
        total=len(models),
    )
    reporter.header()
    provider = get_tts_provider(provider_name)
    for index, model in enumerate(models, start=1):
        span = reporter.start(index=index, provider=provider_name, model=model)
        provider.download_model(model=model)
        reporter.done(span, "local model ready")
    return 0