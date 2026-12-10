"""CLI entrypoint for modoforge-tts-qwen-runtime."""

from __future__ import annotations

import argparse
from functools import partial

from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_runtime_server_common.tts import server as tts_server

from modoforge_tts_qwen_runtime.commands import (
    clone,
    design,
    doctor,
    synthesize,
)
from modoforge_tts_qwen_runtime.manifest import model_scan_rules
from modoforge_tts_qwen_runtime.providers import download_model
from modoforge_tts_qwen_runtime.runtime import RUNTIME, configure_runtime_environment


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-tts-qwen-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "synthesize", add_arguments=synthesize.add_arguments,
        run=synthesize.run, help="synthesize text to audio",
    )
    cli.register_command(
        "clone", add_arguments=clone.add_arguments,
        run=clone.run, help="create a frozen voice prompt",
    )
    cli.register_command(
        "design", add_arguments=design.add_arguments,
        run=design.run, help="create a voice design configuration",
    )
    cli.register_command(
        "server", add_arguments=partial(tts_server.add_arguments, default_batch_size=3),
        run=tts_server.run, help="run the TTS HTTP server",
    )
    cli.register_doctor(doctor.CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_model_downloads(download_model)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    if getattr(args, "command", None) == "server" or not hasattr(args, "device"):
        return
    from modoforge_tts_qwen_runtime.device import resolve_device

    args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
