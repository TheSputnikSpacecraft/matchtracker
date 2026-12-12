# matchtracker

Turns football match video into a live 2D pitch map, with passes and possession.

**Status: M1 of M7.** People are detected, tracked and shown on a pitch map in the browser, using
pretrained models. Teams, passes and real-time speed come later. See the [plan](docs/PLAN.md) and
[decision log](docs/DECISIONS.md).

## Results so far
Both come from one SoccerTrack v2 match (117093); scripts are in `eval/`.

**Pitch mapping** (`eval/pitch_error.py`): 65 hand-marked points, each predicted from the others.

| Method | Median error | 95th percentile |
|---|---|---|
| Plain homography | 6.34 m | 12.28 m |
| Spherical lens + homography | 0.32 m | 1.02 m |

**Speed** (`eval/speed.py`): 100 frames at 4096x1080, Intel Core Ultra 9 185H, PyTorch on CPU.

| Frames processed per second | Median time per frame | Time spent detecting |
|---|---|---|
| 3.53 | 283.3 ms | 257.0 ms |

**Players found in the panorama** (`eval/panorama_detection.py`): 60 frames, at IoU 0.5 and confidence 0.25.

| Model | Found | Recall |
|---|---|---|
| Pretrained YOLO26n | 1198 of 1320 | 90.8% |
| Fine-tuned | [TBD] | [TBD] |

Detection mAP, tracking, team and pass accuracy: [TBD].

## Run it
Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and Node 22.12+. First get access to SoccerTrack v2
(steps in `.env.example`), then:
```bash
uv sync --extra vision
uv run python scripts/download_soccertrack.py --match 117093
uv run python -m matchtracker.api
```
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open http://127.0.0.1:5173 and press **Start**. YOLO's weights (5 MB) download on the first run.

## Train the detector
Open `notebooks/train_detector.ipynb` on Kaggle and follow its first cell. It writes the trained
weights and `detection.json`. Keep the notebook private: SoccerNet's sharing terms are unclear.

## Check it
```bash
uv run ruff check .
uv run mypy
uv run pytest
```

## Known limitations
- Slow motion: processing is several times slower than the video.
- A person's ID can change when players cross or are hidden.
- The ball is often missed or wrong: the model is not trained on football yet.
- Referees look the same as players.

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
| This code | AGPL-3.0 (required by Ultralytics) |
| [SoccerNet SN-GSR-2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) | Tagged GPL-3.0; used for research only, no frames published here |
| [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | CC BY 4.0, gated |
