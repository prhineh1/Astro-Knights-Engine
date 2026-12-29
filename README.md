# Astro Knights Engine

Deterministic rules engine for *Astro Knights* (base set).

## Phase 1.1 Deliverables

- [docs/mvp_scope.md](docs/mvp_scope.md) — Written MVP scope spec (solo Silas + Ylong vs. Architect 0-815, base-set rules & keywords, out-of-scope expansion keywords, and artifact verification notes).
- [data/mvp_manifest.json](data/mvp_manifest.json) — Strict machine-readable manifest covering all base-set supply cards (`001`–`057`), *The Orion System* supply expansion cards (`OS01`–`OS12`), starter cards, hero/homeworld mats, turn-order cards, Architect 0-815 boss/droid decks, and level/difficulty tokens.
- [scripts/validate_manifest.py](scripts/validate_manifest.py) — Zero-dependency validator for `data/mvp_manifest.json`.

## Phase 1.2 Deliverables

- [astro_knights_engine/schema.py](astro_knights_engine/schema.py) — Strict, frozen, JSON-serializable dataclasses for Keywords, Cards (`CardDef`, `CardInstance`, `BossCardDef`, `BossCardInstance`, `MinionInstance`), Player, Homeworld, Boss (deck, active phase, level/difficulty tokens, triggers), Market Row, Turn-Order Pool, and full `GameState`. Every active card, keyword, entity, and trigger carries an explicit `set_id`, and all discard piles are ordered sequences preserving exact play/discard order for the no-shuffle rule.
- [astro_knights_engine/manifest.py](astro_knights_engine/manifest.py) — Deterministic loader that instantiates a validated solo MVP `GameState` from `data/mvp_manifest.json`.
- [schemas/game_state.schema.json](schemas/game_state.schema.json) — Formal JSON Schema (Draft 2020-12) matching `GameState.to_dict()`.
- [tests/test_schema.py](tests/test_schema.py) — Unit tests covering manifest bootstrap, JSON round-trips, ordered discard preservation, Draft 2020-12 schema conformance, and strict rejection of invalid payloads.

## Phase 1.4 Deliverables

- [astro_knights_engine/agents.py](astro_knights_engine/agents.py) — Baseline `RandomAgent` (seeded uniform sampling from `get_legal_actions(state)`) and `HeuristicAgent` (rule-based bot that plays Fuel early, equips weapons, fires equipped weapons, activates full-power abilities, and handles pending resolutions).
- [astro_knights_engine/simulation.py](astro_knights_engine/simulation.py) — Simulation runner (`run_game`, `run_batch`, `summarize_results`) with per-step card conservation, unique instance ID, immutability, and terminal round-trip invariant checks plus exception/stall reporting.
- [scripts/run_simulations.py](scripts/run_simulations.py) — CLI batch runner supporting `--agent`, `--games`, `--start-seed`, `--max-steps`, `--workers`, `--verify-round-trip`, and `--output-json`.
- [tests/test_agents_and_simulation.py](tests/test_agents_and_simulation.py) — Unit tests for agent determinism, heuristic decision rules, failure/stall reporting, and multi-game batch runs.

## Setup (Virtual Environment)

The runtime engine has zero third-party dependencies. Use a local `.venv` for dev/test packages (such as `jsonschema`, used to validate `schemas/game_state.schema.json` in tests):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For a runtime-only installation (no third-party dependencies), run `pip install .`.

## Validate Manifest & Run Tests

```bash
.venv/bin/python scripts/validate_manifest.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_simulations.py --games 1000 --agent both --workers 4
```
