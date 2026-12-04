"""HTTP server subcommand for the TTS runtime."""

from __future__ import annotations

import argparse
from pathlib import Path

from modoforge_runtime_protocol.commands import SERVER_RUN


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="server_command", required=True)
    run_parser = sub.add_parser("run", help="run the runtime HTTP TTS server")
    _add_run_arguments(run_parser)
    run_parser.set_defaults(func=run)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(SERVER_RUN.flag("provider"), required=True)
    parser.add_argument(SERVER_RUN.flag("model"), required=True)
    parser.add_argument(SERVER_RUN.flag("device"), default=None)
    parser.add_argument(SERVER_RUN.flag("load_options_file"), type=Path, default=None)
    parser.add_argument(SERVER_RUN.flag("transport"), choices=["uds", "tcp"], default="uds")
    parser.add_argument(SERVER_RUN.flag("host"), default="127.0.0.1")
    parser.add_argument(SERVER_RUN.flag("port"), type=int, default=0)
    parser.add_argument(SERVER_RUN.flag("socket_path"), default=None)
    parser.add_argument(SERVER_RUN.flag("state_file"), type=Path, required=True)
    parser.add_argument(SERVER_RUN.flag("parent_pid"), type=int, required=True)
    parser.add_argument(SERVER_RUN.flag("orphan_check_interval_sec"), type=float, default=2.0)
    parser.add_argument(SERVER_RUN.flag("auth_token"), default=None)
    parser.add_argument(SERVER_RUN.flag("batch_size"), type=int, default=3)


def run(args) -> int:
    from modoforge_runtime_server_common.tts.server import run as run_server

    return run_server(args)


__all__ = ["add_arguments", "run"]
