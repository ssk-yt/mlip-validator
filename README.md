# mlip-validator

An agentic system for validating **Machine Learning Interatomic Potentials (MLIPs)**.

Given a chemical system, it extracts features, flags domain risks (magnetism,
strong correlation, out-of-distribution elements), runs deterministic validation
calculations (equation of state → bulk modulus via MACE-MP-0), and reports a
**confidence judgement with uncertainty quantification** — even when no DFT
reference value exists. It is exposed as an MCP server for use from Claude Code /
Claude Desktop.

> **Status: Phase 0 (work in progress).** Core primitives + a minimal MCP server
> are implemented and tested. Phonons, NEB, MD, ensemble UQ, and multiple MLIP
> models are out of scope for Phase 0.

## Design principle

**Tools are deterministic; tool-calling is agentic.** The lower layers are pure
functions with no LLM in the loop; the LLM drives tool selection.

```
L4: uncertainty quantification + critique  ─┐ agentic (the calling LLM, steered
L3: interpretation / protocol selection    ─┘ by the server's instructions)
─────────────────────────────────────────────
L2: protocols (composite)                  ─┐ deterministic
L1: primitives (EOS, features, rules, …)   ─┤ (pure functions)
L0: external resources (Materials Project, MACE) ─┘
```

## Phase 0 features

- **Structure retrieval** — Materials Project (`mp-api`) and local CIF files.
- **Feature extraction** — composition, magnetic elements, strong-correlation and
  out-of-distribution heuristics, dimensionality, density.
- **Risk detection** — magnetic elements, strong correlation, OOD elements
  (severity `info` … `critical`).
- **Equation of state** — real MACE-MP-0 volume sweep + ASE EOS fit → bulk
  modulus (GPa). Validated on MgO (~146 GPa, within 10% of the MP DFT value).
- **Uncertainty quantification** — heuristic confidence from domain risk, with
  optional reference-value and ensemble inputs.
- **MCP server** — 9 tools with structured error envelopes; large raw arrays are
  offloaded to disk and retrieved on demand.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.10.

```bash
uv sync
```

The first MACE call downloads the model (a few hundred MB) to `~/.cache/mace/`.

> **Note (Apple Silicon):** MACE-MP-0's float64 weights cannot load on the MPS
> backend, so the calculator automatically falls back to CPU (with a warning).

## Use as an MCP server

1. Copy the example config and add your Materials Project API key:

   ```bash
   cp .mcp.json.example .mcp.json
   # edit .mcp.json -> env.MP_API_KEY  (this file is gitignored)
   ```

   A key is only needed for Materials Project lookups; local CIF input works
   without one.

2. Launch Claude Code in this directory and confirm the server with `/mcp`. The
   server is registered via `.mcp.json` and exposes the validation tools plus the
   agent's operating instructions.

To run the server directly:

```bash
uv run python -m mlip_validator.mcp_server
```

MCP servers do not hot-reload — restart Claude Code / Desktop after code changes.

## Tools

`fetch_structure` · `load_structure_from_cif` · `extract_features` ·
`detect_risks` · `compute_eos` · `assess_uncertainty` ·
`list_available_models` · `estimate_compute_time` · `get_raw_data`

## Reference scenarios

| System | Expectation |
| --- | --- |
| **MgO** | baseline, bulk modulus ≈ 160 GPa, confidence "high" |
| **LaCoO₃** | Co magnetism + strong correlation → severity "high" (pause for confirmation) |
| **PuO₂** | out-of-distribution element → severity "critical" (refuse to compute) |

## Tests

```bash
uv run pytest            # fast, MACE-free
uv run pytest -m slow    # includes a real MACE EOS run
```
