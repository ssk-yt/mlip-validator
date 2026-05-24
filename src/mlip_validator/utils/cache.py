"""Disk cache for deterministic L1/L2 results (§5.9).

L1/L2 outputs are pure functions of (operation, structure, params), so there is
no freshness concern — never bypass the cache for "freshness". Results are JSON
under ``data/results/`` keyed by a sha256 of the canonicalised inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .logging import get_logger

logger = get_logger("cache")

_ENV_DATA_DIR = "MLIP_VALIDATOR_DATA_DIR"


def _data_dir() -> Path:
    """Repo ``data/`` directory (override with ``MLIP_VALIDATOR_DATA_DIR``)."""
    override = os.environ.get(_ENV_DATA_DIR)
    if override:
        return Path(override)
    # src/mlip_validator/utils/cache.py -> parents[3] == repo root
    return Path(__file__).resolve().parents[3] / "data"


def cache_path() -> Path:
    """Directory holding cached computation results; created if missing."""
    path = _data_dir() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _canonical(obj: Any) -> str:
    """Deterministic JSON string (sorted keys) for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def cache_key(operation: str, structure_dict: dict, **params: Any) -> str:
    """Stable key from operation name, structure, and parameters.

    Tuples in params (e.g. ``strain_range``) are normalised to lists so the key
    is invariant to JSON round-tripping.
    """
    payload = {
        "operation": operation,
        "structure": structure_dict,
        "params": params,
    }
    digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    return f"{operation}_{digest[:16]}"


def get_cached(key: str) -> dict | None:
    """Return cached value for ``key`` or ``None`` on miss / unreadable file."""
    fp = cache_path() / f"{key}.json"
    if not fp.exists():
        return None
    try:
        with fp.open("r", encoding="utf-8") as f:
            logger.info("cache hit: %s", key)
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("cache read failed for %s: %s", key, exc)
        return None


def set_cached(key: str, value: dict) -> None:
    """Persist ``value`` under ``key`` (atomic write via temp + replace)."""
    fp = cache_path() / f"{key}.json"
    tmp = fp.with_suffix(".json.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, default=str)
        tmp.replace(fp)
        logger.info("cache write: %s", key)
    except OSError as exc:
        logger.warning("cache write failed for %s: %s", key, exc)
        tmp.unlink(missing_ok=True)
