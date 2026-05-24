"""MLIP calculator loading and process-wide caching (§5.1).

Model load is multi-second, so the MCP server keeps each loaded calculator alive
for the life of the process, keyed by (model, device, dispersion). Never load
MACE inside per-call helpers — go through ``get_calculator``.
"""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from typing import Literal

from ase.calculators.calculator import Calculator

from ..utils.logging import get_logger

logger = get_logger("calculators")

ModelName = Literal["mace-mp-0-small", "mace-mp-0-medium", "mace-mp-0-large"]
Device = Literal["cpu", "mps", "cuda"]

# Our model names map to the size token mace_mp() expects.
_MODEL_SIZE = {
    "mace-mp-0-small": "small",
    "mace-mp-0-medium": "medium",
    "mace-mp-0-large": "large",
}

_calculator_cache: dict[tuple[str, str, bool], Calculator] = {}


def _detect_best_device() -> Device:
    """MPS (Apple Silicon) > CUDA > CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_calculator(
    model: ModelName = "mace-mp-0-medium",
    device: Device | None = None,
    dispersion: bool = False,
) -> Calculator:
    """Return a cached MACE-MP-0 ASE calculator.

    Args:
        model: MACE-MP-0 size variant.
        device: ``None`` auto-selects (MPS > CUDA > CPU).
        dispersion: add D3 dispersion correction.
    """
    if model not in _MODEL_SIZE:
        raise ValueError(
            f"unknown model {model!r}; expected one of {list(_MODEL_SIZE)}"
        )

    requested = device if device is not None else _detect_best_device()

    # MACE-MP-0 weights are float64; MACE loads them via
    # torch.load(map_location=device). MPS cannot hold float64 storage, so the
    # load crashes there regardless of default_dtype. Fall back to CPU when MPS
    # load fails — keeps the MPS>CUDA>CPU preference for setups where it works.
    # [要検証 解消: §4.2 の Apple Silicon MPS フラグ]
    for dev in _device_candidates(requested):
        key = (model, dev, dispersion)
        if key in _calculator_cache:
            return _calculator_cache[key]
        try:
            calc = _load_mace(model, dev, dispersion)
        except (TypeError, RuntimeError) as exc:
            if dev == "mps":
                logger.warning(
                    "MACE load on MPS failed (%s); falling back to CPU", exc
                )
                continue
            raise
        _calculator_cache[key] = calc
        return calc

    raise RuntimeError(f"failed to load MACE model {model!r} on any device")


def _device_candidates(requested: Device) -> list[Device]:
    """Devices to try in order; MPS gets a CPU fallback appended."""
    if requested == "mps":
        return ["mps", "cpu"]
    return [requested]


def _load_mace(model: ModelName, device: Device, dispersion: bool) -> Calculator:
    from mace.calculators import mace_mp

    dtype = "float32" if device == "mps" else "float64"
    logger.info(
        "loading MACE model=%s device=%s dtype=%s dispersion=%s",
        model,
        device,
        dtype,
        dispersion,
    )
    # MACE/torch print progress to stdout — redirect to stderr so MCP stdio
    # (the JSON-RPC channel) is never corrupted.
    with redirect_stdout(sys.stderr):
        calc = mace_mp(
            model=_MODEL_SIZE[model],
            device=device,
            dispersion=dispersion,
            default_dtype=dtype,
        )
    logger.info("MACE loaded: model=%s device=%s", model, device)
    return calc


def clear_calculator_cache() -> None:
    """Drop all cached calculators (frees GPU/MPS memory). Mainly for tests."""
    _calculator_cache.clear()
