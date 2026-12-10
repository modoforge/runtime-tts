"""CLI entrypoint for modoforge-tts-kokoro-runtime."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_runtime_server_common.tts import server as tts_server

from modoforge_tts_kokoro_runtime.commands import (
    design,
    doctor,
    synthesize,
    synthesize_segments,
)
from modoforge_tts_kokoro_runtime.manifest import model_scan_rules
from modoforge_tts_kokoro_runtime.providers import download_model
from modoforge_tts_kokoro_runtime.runtime import RUNTIME, configure_runtime_environment


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-tts-kokoro-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "synthesize", add_arguments=synthesize.add_arguments,
        run=synthesize.run, help="synthesize a single utterance",
    )
    cli.register_command(
        "synthesize-segments", add_arguments=synthesize_segments.add_arguments,
        run=synthesize_segments.run,
        help="synthesize a native multi-voice segment manifest",
    )
    cli.register_command(
        "design", add_arguments=design.add_arguments,
        run=design.run, help="freeze a preset or blended voice profile",
    )
    cli.register_command(
        "server", add_arguments=tts_server.add_arguments,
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
    from modoforge_tts_kokoro_runtime.device import resolve_device

    args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
