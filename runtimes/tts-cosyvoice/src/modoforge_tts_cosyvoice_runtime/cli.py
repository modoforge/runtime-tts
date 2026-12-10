"""CLI entrypoint for modoforge-tts-cosyvoice-runtime."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_runtime_server_common.tts import server as tts_server

from modoforge_tts_cosyvoice_runtime.commands import (
    clone,
    doctor,
    synthesize,
    synthesize_segments,
    voice_convert,
)
from modoforge_tts_cosyvoice_runtime.manifest import model_scan_rules
from modoforge_tts_cosyvoice_runtime.providers import download_model
from modoforge_tts_cosyvoice_runtime.runtime import (
    RUNTIME,
    configure_runtime_environment,
)


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-tts-cosyvoice-runtime",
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
        help="synthesize a native multi-speaker segment manifest",
    )
    cli.register_command(
        "clone", add_arguments=clone.add_arguments,
        run=clone.run, help="freeze a zero-shot voice profile",
    )
    cli.register_command(
        "voice-convert", add_arguments=voice_convert.add_arguments,
        run=voice_convert.run, help="perform CosyVoice voice conversion",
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
    from modoforge_tts_cosyvoice_runtime.device import resolve_device

    args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
