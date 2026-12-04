"""Public runtime errors supplied by the shared runtime SDK."""

from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
    RuntimeError_,
    RuntimeErrorEnvelope,
    TimeoutRuntimeError,
    envelope_from_exc,
)


class UnsupportedOperationError(InvalidArgumentError):
    exit_code = 40
    reason = "unsupported_operation"


__all__ = [
    "RuntimeError_", "MissingDependencyError", "InvalidArgumentError",
    "ProviderExecutionError", "UnsupportedOperationError",
    "TimeoutRuntimeError", "RuntimeErrorEnvelope", "envelope_from_exc",
]
