# matchtracker

Turns football match video into a live 2D pitch map, with teams, possession, passes and
interceptions.

**Status: all milestones (M0-M7) built and measured.** People and the ball are detected by a YOLO model fine-tuned on SoccerNet, tracked, split
into teams by shirt colour, placed on the pitch in metres, and turned into possession and pass
events. A FastAPI server streams this to a React site over a WebSocket. See the
[plan](docs/PLAN.md), [decision log](docs/DECISIONS.md) and [evaluation protocol](eval/README.md).

Public replay: [TBD until deployed].

## How it works
```
video ─► reader process ─► tiled YOLO detector ─► BoT-SORT tracker ─► ball track ─► teams
          (shared memory)   (OpenVINO on CPU/GPU)                     (gap filling)  (shirt colour)
                                                        │
                       pitch map (lens + homography) ◄──┘
                                                        │
                       possession rules ─► passes / interceptions ─► JSON message per frame
                                                        │
                                  FastAPI WebSocket ─► React pitch map   (live)
                                  saved JSON lines  ─► static site      (replay)
```
Live and replay use the same message schema, so the public replay runs the same frontend code.

## Results
Every number comes from a script in `eval/` and is saved in `eval/results/`. The tables for M3-M6
are printed by `python scripts/results_tables.py`.

### Detection on SoccerNet's test split
`eval/detection.py`: 1,470 frames from 3 matches that were not used in training. "People" merges
players, goalkeepers and referees, because the pretrained model cannot tell them apart.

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

### Players found in the SoccerTrack panorama
`eval/panorama_detection.py`: validation match 117093, 60 frames, IoU 0.5, confidence 0.25. Only
players are labelled there. At most one ball per frame is real, so extra ball detections are
false alarms.

| Model | Players found | Recall | Ball detections per frame |
|---|---|---|---|
| Pretrained YOLO26n | 1183 of 1320 | 89.6% | 8.93 |
| Fine-tuned YOLO26n | 1220 of 1320 | 92.4% | 2.68 |
| Fine-tuned YOLO26s | 1252 of 1320 | 94.8% | 2.65 |

The demo uses the fine-tuned YOLO26n: on SoccerNet it is far more accurate than the pretrained
model and gives separate goalkeepers, with far fewer false balls here. YOLO26s finds 2.4 points
more players, but it ran 2.6 times slower in PyTorch on the CPU (`eval/results/speed_football_n.json`
and `speed_football_s.json`, [D14](docs/DECISIONS.md)), and speed decides whether
the demo keeps up live.

### Pitch mapping on the SoccerTrack panorama
`eval/pitch_error.py`: 65 hand-marked points on match 117093, each predicted from the others.

| Method | Median error | 95th percentile |
|---|---|---|
| Plain homography | 6.34 m | 12.28 m |
| Spherical lens + homography | 0.32 m | 1.02 m |

### Pitch mapping on SoccerNet's moving TV camera
`eval/pitch_tv.py`: a YOLO26n-pose model finds 33 pitch landmarks, and RANSAC fits a homography to
them. Scored on 49 test clips (36,750 frames): each labelled person's feet are mapped to the pitch
and compared with their labelled position. Settings were chosen on the valid split
([D27](docs/DECISIONS.md)).

| Homography from | Median error | 95th percentile | Frames without one |
|---|---|---|---|
| The frame's own line labels (the floor) | 0.26 m | 1.26 m | 2.2% |
| Keypoints, first settings (baseline) | 0.67 m | 23.31 m | 27.8% |
| Keypoints, tuned on valid | 0.68 m | **6.51 m** | 25.4% |

The training labels come from fitting each frame to its line labels: 2814 train and 1437 valid
frames kept, median 0.06 m and 0.07 m from their own lines (`eval/results/keypoint_labels.json`).

**Camera cuts** (colour-histogram change): SoccerNet's clips are single shots, so each split's clips
were joined end to end and each join is a cut. With the threshold chosen on valid, 40 of 48 test
joins were found, with 3 false alarms in 36,750 frames (precision 0.93, recall 0.83).

### Tracking on SoccerNet's test split
`eval/tracking.py`: 49 clips of 30 s from 3 matches, people only. Settings were tuned on the valid
split first. "1 in 2" is what the live demo processes.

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
are the other half. All runs are in `eval/results/tracking.json`.

### Tracking on the SoccerTrack panorama
`eval/panorama_tracking.py`: the demo's camera. Settings chosen on the two validation matches,
scored on the two test matches (4 minutes each, the 22 players only). The camera does not move, so
camera-motion correction is off ([D16](docs/DECISIONS.md)).

| Tracker | Validation HOTA | Test HOTA | Test MOTA | Test IDF1 | Test ID switches |
|---|---|---|---|---|---|
| ByteTrack, previous defaults | 0.3658 | 0.2355 | 0.5763 | 0.2136 | 1583 |
| BoT-SORT, previous defaults | 0.3596 | 0.2477 | 0.5812 | 0.2154 | 1539 |
| ByteTrack, tuned on SoccerNet | 0.4806 | 0.3007 | 0.6163 | 0.2931 | 819 |
| BoT-SORT, tuned on SoccerNet (chosen) | **0.5012** | **0.3088** | **0.6173** | **0.2961** | 867 |

Test HOTA per match: 128057 0.3814, 132831 0.2025: far below SoccerNet's TV footage, where
players appear much larger.

### Ball on SoccerNet's test split
`eval/ball.py`: 49 clips, 1 frame in 2. A hit is within 2 ball widths of the label.

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Most confident candidate (baseline) | 0.9369 | 0.5969 | 0.7292 |
| Track | 0.9527 | 0.5782 | 0.7196 |
| Track and fill gaps | 0.8714 | **0.7002** | **0.7765** |

Filling gaps needs a few frames of future, so the ball is shown 0.96 s late ([D18](docs/DECISIONS.md)).

### Teams on SoccerNet
`eval/teams.py`: on labelled boxes, 1 frame in 75. Each clip learns its two kits from its first 5
of those frames, then labels the players in the rest. Valid split 58 clips, test split 49 clips.
Time per crop is on the laptop CPU, from the test run (the valid run measured 0.32 ms and 350 ms).

| Method | Valid players | Test players | Test, vote per player | Test goalkeepers | Time per crop |
|---|---|---|---|---|---|
| Shirt colour (baseline, chosen) | **0.8749** | **0.9666** | **0.9811** | **0.8686** | 0.22 ms |
| SigLIP embeddings | 0.6806 | 0.6745 | 0.6769 | 0.6569 | 119.68 ms |

The simple baseline won, so it stayed ([D25](docs/DECISIONS.md)). Goalkeepers get the team that
defends their goal ([D24](docs/DECISIONS.md)).

### Passes and interceptions on SoccerTrack
`eval/events.py`: the full pipeline runs on each 4-minute clip, and its events are matched one to
one with the labelled ones within ±1 s. The rules' three settings were tuned on the validation
matches only. The labelled ball track is never used as input, because it was built from the pass
labels ([D21](docs/DECISIONS.md)).

| Method | Matches | Pass P | Pass R | Pass F1 | Int. P | Int. R | Int. F1 |
|---|---|---|---|---|---|---|---|
| Nearest player (baseline) | validation | 0.4565 | 0.6176 | 0.525 | 0.0536 | 0.4286 | 0.0952 |
| Nearest player (baseline) | test | 0.1532 | 0.25 | 0.1899 | 0.0662 | 0.4545 | 0.1156 |
| Possession rules | validation | 0.8333 | 0.4902 | **0.6173** | 0.1739 | 0.1905 | 0.1818 |
| Possession rules | test | 0.5333 | 0.1176 | **0.1928** | 0.1786 | 0.2273 | **0.2** |
| Possession rules on labelled players | validation | 0.8421 | 0.4706 | 0.6038 | 0.16 | 0.1905 | 0.1739 |
| Possession rules on labelled players | test | 0.3684 | 0.1029 | 0.1609 | 0.1667 | 0.2273 | 0.1923 |

| Match | Split | Team accuracy on panorama | Labelled passes | Labelled interceptions |
|---|---|---|---|---|
| 117093 | validation | 0.8772 | 43 | 11 |
| 132877 | validation | 0.9567 | 59 | 10 |
| 128057 | test | 0.8661 | 25 | 14 |
| 132831 | test | 0.9171 | 43 | 8 |

**Read with care:** only 4 clips exist, with 170 labelled passes in all. The test scores are far
below validation, and giving the rules the labelled players instead of tracked ones does not help,
so the players are not the problem. The ball is: where our ball was shown at a labelled touch, it
was within 2 m of the touching player 82% and 74% of the time on the validation matches, but 39%
and 62% on the test matches (`checks` in `eval/results/events.json`, at the label clock that fits
our ball best).

### Speed
`eval/speed_matrix.py`: the full pipeline on match 117093 (4096x1080, 1 frame in 2), on an Intel
Core Ultra 9 185H laptop, plugged in. Each setup ran in 3 interleaved rounds; the table shows the
median. "Serial" reads and detects on the main thread; "pipelined" reads frames in another
process and detects the next frame while this one is tracked. Throughput runs drop nothing.

| Detector | Device | Engine | Frames per second | Median detection |
|---|---|---|---|---|
| PyTorch FP32 | CPU | serial | 2.7 | 320.8 ms |
| PyTorch FP32 | CPU | pipelined | 2.85 | 328.5 ms |
| OpenVINO FP32 | CPU | serial | 3.51 | 218.0 ms |
| OpenVINO INT8 | CPU | serial | 5.81 | 137.2 ms |
| OpenVINO INT8 | CPU | pipelined | 7.6 | 129.9 ms |
| OpenVINO FP32 | GPU | serial | 8.03 | 84.8 ms |
| OpenVINO FP32 | GPU | pipelined | 12.88 | 77.2 ms |
| OpenVINO INT8 | GPU | pipelined | 14.46 | 68.7 ms |

Live, at the video's pace:

| Detector | Device | Engine | Frames per second | Median latency | 95th pct latency | Frames dropped |
|---|---|---|---|---|---|---|
| PyTorch FP32 | CPU | pipelined | 2.89 | 809.6 ms | 1280.7 ms | 77% |
| OpenVINO INT8 | CPU | pipelined | 5.9 | 395.8 ms | 494.0 ms | 55% |
| OpenVINO FP32 | GPU | serial | 9.25 | 156.4 ms | 211.5 ms | 26% |
| OpenVINO FP32 | GPU | pipelined | 12.16 | 185.1 ms | 248.1 ms | 3% |

The video offers 12.5 frames a second (25 fps, 1 in 2). OpenVINO on the Arc GPU, pipelined, keeps
up with it: 4.8 times the baseline's throughput, 3% of frames dropped, and a median of 185 ms
from reading a frame to its message being ready ([D28](docs/DECISIONS.md)). Not included: the
0.96 s ball delay and the browser's drawing time.

**Accuracy after export** (`eval/panorama_detection.py` on test match 128057, 60 frames; INT8 was
calibrated on validation matches only):

| Model | Players found | Recall | Ball detections per frame |
|---|---|---|---|
| PyTorch FP32 | 1186 of 1320 | 89.85% | 0.37 |
| OpenVINO FP32 | 1186 of 1320 | 89.85% | 0.37 |
| OpenVINO INT8 | 1189 of 1320 | 90.08% | 0.30 |

The panorama has no ball labels, so whether INT8's fewer ball detections are fewer false alarms
or fewer real balls is not measured.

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

If `frontend/dist` is built (`npm run build` in `frontend/`), the server also serves the site: open
http://127.0.0.1:8000 and press **Start**. For frontend development, run `npm install` and
`npm run dev` in `frontend/` and open http://127.0.0.1:5173 instead.

**Faster, with OpenVINO** on an Intel CPU or GPU:
```bash
uv run python scripts/export_detector.py --weights weights/football_n.pt
uv run python -m matchtracker.api --weights weights/football_n_openvino_model --device xpu
```
This is the fastest measured setup (above). `--device` is `cpu` or `xpu` (Intel GPU); on a CPU,
use `weights/football_n_int8_openvino_model`. The INT8 model is calibrated on tiles from the
validation matches only.

**With Docker** (CPU only), after downloading a match and the weights as above:
```bash
docker compose up --build
```
Then open http://localhost:8000. Data and weights are mounted from this folder, never copied into
the image. Docker on Windows cannot reach the Intel GPU, so this runs on the CPU.

## Build the public replay
The replay is a static site: recorded frame messages plus a video with boxes drawn on it. No
server or model is needed to view it.
```bash
uv sync --extra vision --extra replay          # replay adds ffmpeg, to encode the video
uv run python eval/events.py --record          # writes data/replays/<match>.jsonl
uv run python scripts/build_replay.py --match 117093
cd frontend && npm run build:replay            # writes frontend/dist
```
`frontend/dist` (about 29 MB: a 24 MB H.264 video and the frame messages) can be hosted on any
static host, for example by dragging the folder onto Netlify's deploy page. It shows SoccerTrack v2 video (CC BY 4.0) and
credits it; no SoccerNet frames are included.

## Train the detector
Open `notebooks/train_detector.ipynb` on Kaggle and follow its first cell. It writes the trained
weights and `detection.json`. Put `football_n.pt` and `football_s.pt` in `weights/`, and
`detection.json` in `eval/results/`. Keep the notebook private: SoccerNet's sharing terms are unclear.

## Check it
```bash
uv run ruff check .
uv run mypy
uv run pytest
cd frontend && npm test && npm run build
```

## Known limitations
- **The ball on the panorama.** The ball is a few pixels wide there; the detector misses it most
  of the time on the test matches, and so pass scores on those matches are low.
- **IDs on the panorama.** Test HOTA is 0.20 on match 132831: small players who cross often
  swap IDs. Team votes use only the last 10 descriptions, so a swapped ID soon gets the right
  team, but its pass history does not.
- **Delay.** The ball is shown 0.96 s after the frame, because gap filling waits for the next
  detections.
- **CPU only means gaps.** Live on the CPU alone (and so in Docker), most frames are dropped
  (55-77% in the speed runs). With such gaps the tracker loses players between processed frames,
  so noticeably fewer appear on the map. On the Intel GPU 3% are dropped.
- **Referees on the panorama** are labelled as players: SoccerNet's referees wear different kits.
- **Few matches.** Each score above comes from 2-3 matches, so it says little about other
  stadiums, kits or lighting.
- **TV footage is evaluated, not live.** The keypoint model maps SoccerNet's moving camera
  offline (above), but the live demo uses SoccerTrack's fixed panorama: SoccerNet frames cannot
  be published. A quarter of TV frames get no homography.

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
