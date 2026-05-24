"""stderr logging for the MLIP validator.

CRITICAL: stdout is the MCP JSON-RPC channel. Never ``print()`` from any code
reachable by the MCP server — it corrupts the protocol. Use this logger, or
``sys.stderr.write``. Noisy third-party stdout (ASE, MACE) must be wrapped in
``with redirect_stdout(sys.stderr):`` at the call site (see core/eos.py).
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def _configure() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    )
    root = logging.getLogger("mlip_validator")
    # Avoid duplicate handlers if reconfigured (e.g. test reruns).
    if not root.handlers:
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False  # don't leak to the root logger (which may hit stdout)
    _CONFIGURED = True


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a stderr-bound logger under the ``mlip_validator`` namespace."""
    _configure()
    if name is None or name == "mlip_validator":
        return logging.getLogger("mlip_validator")
    return logging.getLogger(f"mlip_validator.{name}")


# Module-level convenience logger.
logger = get_logger()
