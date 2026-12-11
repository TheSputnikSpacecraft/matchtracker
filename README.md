# matchtracker

Turns football match video into a live 2D pitch map, with passes and possession.

**Status: M0 of M7 (foundation and data check).** The tracker itself is not built yet.
See the [plan](docs/PLAN.md) and [decision log](docs/DECISIONS.md).

## Results
All metrics are [TBD] until their evaluation script has run.

## Set up
Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).
```bash
uv sync
uv run pytest
```

## Look at the data
```bash
# Fetch one clip (1 frame in 250), then draw its labels
uv run python scripts/download_soccernet.py --split test --clips SNGS-147 --every 250
uv run python scripts/annotate_sample.py --split test --clip SNGS-147 --frame 1

# Summarise every SoccerNet label; writes eval/results/data_report.json
uv run python scripts/data_report.py
```
SoccerTrack v2 is gated; `.env.example` has the access steps. Once you have access:
```bash
uv run python scripts/download_soccertrack.py --match 117093
uv run python scripts/annotate_soccertrack.py --match 117093
```

## Licences
| Item | Licence |
|---|---|
| This code | AGPL-3.0 (required by Ultralytics, used from M1) |
| [SoccerNet SN-GSR-2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) | Tagged GPL-3.0; used for research only, no frames published here |
| [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | CC BY 4.0, gated |
