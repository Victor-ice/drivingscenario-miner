# Testing

*Part of [Driving Scenario Miner](../README.md).*

```bash
docker compose run --rm api pytest    # real PostgreSQL + pgvector, HashEmbedder
docker compose run --rm api ruff check .
docker compose run --rm api pytest -m clip   # optional: needs the real CLIP weights
docker compose run --rm api pytest -m training   # train-compare end to end on fixture data
```

Tests run against a real PostgreSQL with pgvector (a `scenario_miner_test` database on the
compose `db` service); there is no SQLite or in-memory vector stand-in. They build a tiny
synthetic dataset in the nuScenes table format and use a deterministic `HashEmbedder`, so
they need neither the real data nor CLIP weights. CI
([workflow](../.github/workflows/ci.yml)) runs lint and tests on every push with a
`pgvector/pgvector:pg16` service container. A separate CI step runs the Prefect pipeline end
to end on the synthetic data: two drops, a rerun that does nothing, an outage through a small
in-process TCP forwarder (real refused connections, no toxiproxy needed) with two failed
attempts and a recovery, and a run that exhausts its retries and sends exactly one alert to a
local test receiver. The same step verifies both snapshots the flow made. `verify` is also
tested on its own, including refusals when code, rules, inputs (a non-front camera image
included) or tags change. Another CI step runs `train-compare` end to end on the synthetic
data with a tiny budget, 2 folds and MLflow writing to a temporary local store
(`pytest -m training`). The VLM needs a GPU, so CI tests its parsing, storage and report
with a fake model; the real model and the real comparison run only locally, and their
recorded output is in [Training data experiment](training-experiment.md) and [VLM tags](vlm-tags.md).
