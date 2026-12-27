# Astro Knights Engine

Deterministic rules engine for *Astro Knights* (base set).

## Phase 1.1 Deliverables

- [docs/mvp_scope.md](docs/mvp_scope.md) — Written MVP scope spec (solo Silas + Ylong vs. Architect 0-815, base-set rules & keywords, out-of-scope expansion keywords, and artifact verification notes).
- [data/mvp_manifest.json](data/mvp_manifest.json) — Strict machine-readable manifest covering all base-set supply cards (`001`–`057`), *The Orion System* supply expansion cards (`OS01`–`OS12`), starter cards, hero/homeworld mats, turn-order cards, Architect 0-815 boss/droid decks, and level/difficulty tokens.
- [scripts/validate_manifest.py](scripts/validate_manifest.py) — Zero-dependency validator for `data/mvp_manifest.json`.

## Validate Manifest

```bash
python3 scripts/validate_manifest.py
```
