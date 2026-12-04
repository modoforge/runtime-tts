"""Path validation helpers bound to this runtime's error type."""

from __future__ import annotations

from modoforge_runtime_common.cli_helpers import (
    make_path_validators,
    safe_segment_name,
)

from ..errors import InvalidArgumentError

require_absolute, require_file, optional_file = make_path_validators(
    InvalidArgumentError,
)

__all__ = [
    "require_absolute",
    "require_file",
    "optional_file",
    "safe_segment_name",
]
