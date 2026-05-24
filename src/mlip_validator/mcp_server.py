"""MCP server — the interface layer (§6).

Wraps the deterministic L1 primitives + minimal L4 (uq) as MCP tools. The
agentic layer (L3/L4) is the calling Claude, steered by the runtime agent
instructions loaded from ``agent_instructions.md`` into ``FastMCP(instructions=)``
(see memory: runtime-claude-md-placement — this is hosted here, not in CLAUDE.md).

Tools return structured envelopes:
    {"status": "ok", "data": ...}
    {"status": "error", "error_type": ..., "recoverable": bool, "suggestions": [...]}
so the agent can decide to retry, adapt, or escalate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP

from .core import eos, features, rules, structures, uq
from .core.eos import ConvergenceError
from .core.structures import StructureNotFoundError
from .utils.cache import cache_key, cache_path, get_cached, set_cached
from .utils.logging import get_logger

logger = get_logger("mcp_server")


def _load_instructions() -> str:
    """Runtime agent instructions (§7.1) shipped alongside this module."""
    path = Path(__file__).parent / "agent_instructions.md"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("could not read agent_instructions.md: %s", exc)
        return "MLIP validation agent."


mcp = FastMCP("mlip-validator", instructions=_load_instructions())


# --------------------------------------------------------------------------- #
# Response helpers
# --------------------------------------------------------------------------- #
def _ok(data: Any) -> dict:
    return {"status": "ok", "data": data}


def _err(
    error_type: str,
    message: str,
    recoverable: bool,
    suggestions: list[str],
) -> dict:
    return {
        "status": "error",
        "error_type": error_type,
        "message": message,
        "recoverable": recoverable,
        "suggestions": suggestions,
    }


def _safe(fn: Callable[[], Any]) -> dict:
    """Run ``fn`` and map exceptions to structured errors (§6.4)."""
    try:
        return _ok(fn())
    except StructureNotFoundError as exc:
        return _err(
            "not_found",
            str(exc),
            recoverable=True,
            suggestions=[
                "化学式/mp_id を確認する",
                "spacegroup フィルタを外す",
            ],
        )
    except ConvergenceError as exc:
        return _err(
            "convergence",
            str(exc),
            recoverable=True,
            suggestions=[
                "緩和の収束基準を緩める (fmax_relax を増やす)",
                "初期構造を確認する",
            ],
        )
    except ValueError as exc:
        return _err("invalid_input", str(exc), recoverable=True, suggestions=[])
    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            return _err(
                "out_of_memory",
                msg,
                recoverable=False,
                suggestions=["より小さい系で試す", "より小さいモデルを使う"],
            )
        if "MP_API_KEY" in msg:
            return _err(
                "missing_api_key",
                msg,
                recoverable=False,
                suggestions=["MP_API_KEY 環境変数を設定する (.mcp.json の env など)"],
            )
        return _err("runtime", msg, recoverable=False, suggestions=[])
    except Exception as exc:  # last resort — never leak a raw traceback to stdout
        logger.exception("unexpected tool error")
        return _err("unexpected", str(exc), recoverable=False, suggestions=[])


# --------------------------------------------------------------------------- #
# Structure tools
# --------------------------------------------------------------------------- #
@mcp.tool()
def fetch_structure(
    formula: str | None = None,
    mp_id: str | None = None,
    spacegroup: int | None = None,
) -> dict:
    """Materials Project から構造を取得。

    formula または mp_id のいずれかを指定(両方可)。複数該当時は最安定
    (energy_above_hull 最小)を返す。DFT 計算値があれば含まれる。
    """
    return _safe(
        lambda: structures.fetch_from_mp(
            formula=formula, mp_id=mp_id, spacegroup=spacegroup
        )
    )


@mcp.tool()
def load_structure_from_cif(filepath: str) -> dict:
    """CIF ファイル(ローカルパス)から構造をロード。"""
    return _safe(lambda: structures.load_cif(filepath))


# --------------------------------------------------------------------------- #
# Feature / risk tools
# --------------------------------------------------------------------------- #
@mcp.tool()
def extract_features(structure_dict: dict) -> dict:
    """系の特徴を抽出。返り値は detect_risks の入力となる。"""
    return _safe(lambda: features.extract_features(structure_dict))


@mcp.tool()
def detect_risks(features_dict: dict) -> dict:
    """系の特徴からドメインリスクを検出。重大度別に列挙し推奨検証を付す。"""
    return _safe(lambda: rules.detect_risks(features_dict))


# --------------------------------------------------------------------------- #
# Property computation
# --------------------------------------------------------------------------- #
def _compute_eos_payload(
    structure_dict: dict,
    model: str,
    n_volumes: int,
    strain_range: tuple[float, float],
) -> dict:
    result = eos.compute_eos(
        structure_dict,
        model=model,
        n_volumes=n_volumes,
        strain_range=strain_range,
    )
    # §6.3: keep the large raw array out of the LLM context — save it and return
    # a path + summary. Retrieve later via get_raw_data.
    raw_data = result.pop("raw_data")
    key = cache_key(
        "eos_raw",
        structure_dict,
        model=model,
        n_volumes=n_volumes,
        strain_range=list(strain_range),
    )
    set_cached(key, {"raw_data": raw_data})
    result["raw_data_path"] = str(cache_path() / f"{key}.json")
    result["raw_data_summary"] = {
        "n_points": len(raw_data),
        "first": raw_data[0] if raw_data else None,
        "last": raw_data[-1] if raw_data else None,
    }
    return result


@mcp.tool()
def compute_eos(
    structure_dict: dict,
    model: str = "mace-mp-0-medium",
    n_volumes: int = 9,
    strain_range: tuple[float, float] = (-0.05, 0.05),
) -> dict:
    """EOS フィットでバルク弾性率(GPa)を計算。

    所要時間の目安: estimate_compute_time を先に呼ぶこと。生データ(V,E)は
    ファイルに退避され、raw_data_path / raw_data_summary が返る。
    """
    return _safe(
        lambda: _compute_eos_payload(structure_dict, model, n_volumes, strain_range)
    )


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #
@mcp.tool()
def assess_uncertainty(
    primary_result: dict,
    structure_dict: dict,
    features_dict: dict,
    risks_dict: dict,
    reference_value: float | None = None,
    ensemble_results: list[dict] | None = None,
) -> dict:
    """検証結果の不確実性を評価。

    参照値があれば直接比較、無ければドメインリスク等から heuristic スコアを出す。
    primary_result には比較対象スカラを 'primary_value' で渡すか、bulk_modulus_GPa
    のような既知キーを含めること。
    """
    return _safe(
        lambda: uq.assess_uncertainty(
            primary_result=primary_result,
            structure_dict=structure_dict,
            features_dict=features_dict,
            risks_dict=risks_dict,
            reference_value=reference_value,
            ensemble_results=ensemble_results,
        )
    )


# --------------------------------------------------------------------------- #
# Meta / data retrieval
# --------------------------------------------------------------------------- #
@mcp.tool()
def list_available_models() -> dict:
    """利用可能な MLIP モデルとカバレッジ情報。"""
    return _ok(
        {
            "models": [
                {
                    "name": "mace-mp-0-small",
                    "description": "MACE-MP-0 small variant, fastest",
                    "training_data": "MPtrj (~1.6M structures)",
                },
                {
                    "name": "mace-mp-0-medium",
                    "description": "MACE-MP-0 medium variant, recommended (default)",
                    "training_data": "MPtrj (~1.6M structures)",
                },
                {
                    "name": "mace-mp-0-large",
                    "description": "MACE-MP-0 large variant, most accurate, slowest",
                    "training_data": "MPtrj (~1.6M structures)",
                },
            ],
            "note": (
                "全て MACE-MP-0。超ウラン元素 (Pu, Am, …) は学習データにほぼ無い。"
                "このマシンでは MPS 非対応のため CPU 実行 (MACE-MP-0 float64 制約)。"
            ),
        }
    )


@mcp.tool()
def estimate_compute_time(
    structure_dict: dict,
    protocol: str,
    model: str = "mace-mp-0-medium",
) -> dict:
    """計算時間の事前見積もり(経験則、CPU 基準)。"""

    def _estimate() -> dict:
        n_atoms = len(structure_dict.get("sites", []))
        if protocol != "eos":
            return {
                "protocol": protocol,
                "estimate_seconds": None,
                "note": f"protocol '{protocol}' は Phase 0 では未対応",
            }
        n_volumes = 9
        # Observed baseline: ~8 atoms x 7 volumes (relax) ~5s on CPU.
        seconds = max(5.0, n_atoms * n_volumes * 0.2)
        return {
            "protocol": "eos",
            "n_atoms": n_atoms,
            "estimate_seconds": round(seconds, 1),
            "estimate_human": f"約 {seconds/60:.1f} 分" if seconds > 90 else f"約 {seconds:.0f} 秒",
            "assumptions": (
                f"model={model}, n_volumes={n_volumes}, relax_each=True, "
                "device=cpu。初回はモデルロードで +数十秒。"
            ),
        }

    return _safe(_estimate)


@mcp.tool()
def get_raw_data(path: str) -> dict:
    """保存された生データ(EOS の (V,E) 等)をパスから取得。"""

    def _read() -> dict:
        resolved = Path(path).resolve()
        # Only read from our results cache dir.
        if cache_path().resolve() not in resolved.parents:
            raise ValueError(f"path is outside the results cache: {path}")
        key = resolved.stem
        cached = get_cached(key)
        if cached is None:
            raise StructureNotFoundError(f"no raw data at {path}")
        return cached

    return _safe(_read)


if __name__ == "__main__":
    mcp.run()
