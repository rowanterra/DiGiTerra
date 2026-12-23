# Rerun log

One row for each result whose input changed. Mark "done" with the new record after the rerun. A row is not deleted (CMP-004, step 11.8).

| record | input that changed | date | status |
| --- | --- | --- | --- |
| `docs/every_model_sweep_2026-09-25d.json` and the other dated records | (none since 2026-09-25) | | current |
| `docs/artifact_roundtrip_2026-09-25c.json` | Typed settings reach the estimators since version 0.3.0, and the round-trip script sent values of other models (62 of 69 trained) | 2026-12-23 | done: `docs/artifact_roundtrip_2026-12-23.json` (69 of 69) |
| `docs/every_model_sweep_2026-09-25c.json` | Files of version 0.3.0 | 2026-12-23 | done: `docs/every_model_sweep_2026-12-23.json` (69 of 69) |
