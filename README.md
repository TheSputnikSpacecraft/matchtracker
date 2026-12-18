# matchtracker

Turns football match video into a live 2D pitch map, with passes and possession.

**Status: M2 of M7.** People and the ball are detected by a YOLO model fine-tuned on SoccerNet,
tracked, and shown on a pitch map in the browser. Teams, passes and real-time speed come later. See
the [plan](docs/PLAN.md), [decision log](docs/DECISIONS.md) and [evaluation protocol](eval/README.md).

## Results so far
Every number comes from a script in `eval/`. Results are in `eval/results/`.

**Detection on SoccerNet's test split** (`eval/detection.py`): 1,470 frames from 3 matches that were
not used in training. "People" merges players, goalkeepers and referees, because the pretrained model
cannot tell them apart.

| Model | Input size | People AP50 | People AP50-95 | Ball AP50 | Ball AP50-95 |
|---|---|---|---|---|---|
| Pretrained YOLO26n (baseline) | 1280 | 0.846 | 0.470 | 0.201 | 0.068 |
| Fine-tuned YOLO26n | 640 | 0.916 | 0.516 | 0.140 | 0.040 |
| Fine-tuned YOLO26n | 1280 | 0.952 | 0.575 | 0.324 | 0.117 |
| Fine-tuned YOLO26s | 1280 | **0.960** | **0.593** | **0.424** | **0.156** |

AP50 for each role (fine-tuned models only, at 1280):

| Model | Player | Goalkeeper | Referee |
|---|---|---|---|
| YOLO26n | 0.944 | 0.572 | 0.711 |
| YOLO26s | 0.945 | 0.628 | 0.680 |

Ball AP50 for the fine-tuned YOLO26s ranges from 0.323 to 0.479 across the three test matches.
Per-match results are in `eval/results/detection.json`.

**Players found in the SoccerTrack panorama** (`eval/panorama_detection.py`): validation match 117093,
60 frames, IoU 0.5, confidence 0.25. Only players are labelled there. At most one ball per frame is
real, so extra ball detections are false alarms.

| Model | Players found | Recall | Ball detections per frame |
|---|---|---|---|
| Pretrained YOLO26n | 1198 of 1320 | 90.8% | 7.67 |
| Fine-tuned YOLO26n | 1197 of 1320 | 90.7% | 1.78 |
| Fine-tuned YOLO26s | 1266 of 1320 | 95.9% | 3.42 |

**Speed** (`eval/speed.py`): 100 frames at 4096x1080, processing 1 frame in 2, on an Intel Core
Ultra 9 185H with PyTorch on the CPU. All three models were timed back to back.

| Model | Frames per second | Median time per frame | 95th percentile | Median detection time |
|---|---|---|---|---|
| Pretrained YOLO26n | 2.61 | 346.4 ms | 540.3 ms | 307.9 ms |
| Fine-tuned YOLO26n | 2.57 | 382.2 ms | 511.6 ms | 340.3 ms |
| Fine-tuned YOLO26s | 1.00 | 982.4 ms | 1190.0 ms | 937.4 ms |

The demo uses the fine-tuned YOLO26n: it is as fast as the baseline, and gives far fewer false balls
and separate goalkeepers. YOLO26s is more accurate but 2.6 times slower, so it is reconsidered after
the speed work in M6 ([D14](docs/DECISIONS.md)).

**Pitch mapping** (`eval/pitch_error.py`): 65 hand-marked points on match 117093, each predicted from
the others.

| Method | Median error | 95th percentile |
|---|---|---|
| Plain homography | 6.34 m | 12.28 m |
| Spherical lens + homography | 0.32 m | 1.02 m |

**Tracking on SoccerNet's test split** (`eval/tracking.py`): 49 clips of 30 s from 3 matches, people
only. Settings were tuned on the valid split first. "1 in 2" is what the live demo processes.

| Tracker | Boxes from | Frames | HOTA | MOTA | IDF1 | ID switches |
|---|---|---|---|---|---|---|
| ByteTrack (baseline) | our detector | every | 0.5806 | 0.8702 | 0.6845 | 2295 |
| BoT-SORT, camera motion | our detector | every | **0.6104** | **0.8897** | **0.7105** | 1983 |
| ByteTrack (baseline) | our detector | 1 in 2 | 0.5238 | 0.8255 | 0.6204 | 3486 |
| BoT-SORT, no camera motion | our detector | 1 in 2 | 0.5356 | 0.8424 | 0.6162 | 3816 |
| BoT-SORT, camera motion | our detector | 1 in 2 | **0.6012** | **0.8763** | **0.7068** | 1839 |
| BoT-SORT, camera motion | labels | 1 in 2 | 0.7899 | 0.9849 | 0.8056 | 1133 |

At 1 in 2 frames, BoT-SORT with camera motion beats ByteTrack in each test match (HOTA 0.5722 vs 0.5225,
0.6398 vs 0.5642, 0.5902 vs 0.4826). Fed the labelled boxes, the same tracker reaches HOTA 0.7899. So
perfect detection would close about half of the gap to a perfect score; the tracker's own mistakes
are the other half. All runs are in
`eval/results/tracking.json`.

Team and pass accuracy: [TBD].

## Run it
Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and Node 22.12+. First get access to SoccerTrack v2
(steps in `.env.example`), then:
```bash
uv sync --extra vision
uv run python scripts/download_soccertrack.py --match 117093
uv run python -m matchtracker.api
```
This uses `weights/football_n.pt`, which you get by training (below). The trained weights are not
published, because SoccerNet's terms are unclear. To use the pretrained model instead, which
downloads by itself (5 MB), start the server with
`uv run python -m matchtracker.api --weights weights/yolo26n.pt`.
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open http://127.0.0.1:5173 and press **Start**.

## Train the detector
Open `notebooks/train_detector.ipynb` on Kaggle and follow its first cell. It writes the trained
weights and `detection.json`. Put `football_n.pt` and `football_s.pt` in `weights/`, and
`detection.json` in `eval/results/`. Keep the notebook private: SoccerNet's sharing terms are unclear.

## Check it
```bash
uv run ruff check .
uv run mypy
uv run pytest
```

## Known limitations
- Slow motion: processing is several times slower than the video.
- A person's ID can change when players cross or are hidden.
- The ball is often missed or wrong: ball AP50 is 0.32 for the model the demo uses.
- On the SoccerTrack panorama, the referee is labelled as a player. SoccerNet's referees wear
  different kits, so this role does not carry over.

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
