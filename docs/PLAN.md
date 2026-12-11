# Plan: live football match tracker

## Findings that shaped the plan
1. **SoccerTrack v2 solves the public-demo problem.** It is CC BY 4.0 (video included) and has pass labels and player positions in metres. It is access-gated on Hugging Face, so its terms must be accepted first.
2. **The development laptop has no NVIDIA GPU.** Speed work targets OpenVINO on the Intel CPU and Arc graphics. The laptop's NPU is out: Ultralytics says YOLO26 needs a newer Intel chip.
3. **One dataset isn't enough.** SoccerNet has the moving TV-style camera (benchmarks). SoccerTrack v2 has a static 4K panorama (demo and passes). Players and the ball are tiny in a panorama, so we run detection on overlapping tiles.

## Tech choices
| Part | Choice | Why | Rejected |
|---|---|---|---|
| Language | Python 3.12, `uv` | Already installed (3.12); reproducible lockfile | 3.13: higher package-compatibility risk |
| Detector | Ultralytics YOLO26, small size, fine-tuned | Fast; built-in OpenVINO/ONNX export | RT-DETR/YOLOX: permissive licence but more setup |
| Tracker | ByteTrack, compared with BoT-SORT | Cheap; no appearance model | DeepSORT: slower |
| Ball | Highest-confidence path + short-gap interpolation | Simple, explainable | Dedicated ball network: only if recall is poor |
| Teams | k-means on jersey colour, then SigLIP embeddings + k-means | Gives a real baseline comparison | Supervised classifier: needs labels per match |
| Pitch | YOLO-pose keypoints + OpenCV RANSAC homography | Learned and robust to occlusion | Pure line detection: fragile |
| Runtime | `multiprocessing` + shared memory | Avoids copying large frames between processes | Threads: Python's GIL |
| Inference | PyTorch → ONNX → OpenVINO | Fits the hardware | TensorRT: stretch only |
| Backend | FastAPI + WebSocket + pydantic | Typed messages shared by REST and WebSocket | – |
| Frontend | Vite + React + TypeScript, SVG pitch | Static build hosts free | Next.js: server features unused |

## Datasets and licences
| Dataset | Used for | Licence status |
|---|---|---|
| SoccerTrack v2 (10 matches, 145 GB; we take only what we need) | Public demo, pass evaluation, panorama fine-tuning | CC BY 4.0, gated. Credit it. |
| SoccerNet SN-GSR-2025 (35.1 GB) | Detection, tracking, teams, pitch mapping | Tagged GPL-3.0 on Hugging Face; no gate or NDA seen. Official terms still unconfirmed. **No frames published.** |
| SoccerNet tracking (57 train / 49 test clips) | Not needed: GSR already labels the ball | Terms not stated on the repo. |
| Roboflow football sets | Optional extra training data | **Unverified** (pages blocked). Not used unless verified. |

Ultralytics' AGPL-3.0 means our repo is AGPL-3.0 too: anyone offering it as a network service must share their source.

## Architecture
```mermaid
flowchart LR
  V[Video file / webcam / RTSP] --> D[Decode process]
  D -->|shared-memory frames| I[Inference process<br/>tiles, batching, OpenVINO]
  I -->|boxes + keypoints| T[Tracking process<br/>IDs, teams, homography, events]
  T -->|JSON messages| A[FastAPI<br/>REST + WebSocket]
  A --> W[React site]
  T -->|same JSON, saved| R[Replay file] --> P[Public static site]
```
- **One message schema** serves live and replay, so the public site runs the same frontend code.
- **Live mode drops old frames** when inference falls behind, keeping delay bounded; drops are counted. **Eval mode never drops**, so results are repeatable.
- Windows starts each process fresh, so each loads its model once and reuses it.

## Milestones (about 75 hours; roughly 4 weeks at 20 h/week)
A rough end-to-end demo lands at M1.

| | Deliverable | Done when | Hours |
|---|---|---|---|
| **M0** Foundation + data check | Repo layout, config, CI, download scripts, dataset schema report; `docs/PLAN.md`, `docs/DECISIONS.md` | Lint and tests pass; one annotated sample from each dataset | 6 |
| **M1** Rough end-to-end | Pretrained YOLO, ByteTrack, manually set homography, WebSocket, basic minimap | Dots move in the browser while a clip plays | 10 |
| **M2** Detector | Colab/Kaggle notebook that resumes; fine-tuned model | Per-class mAP vs pretrained baseline | 10 |
| **M3** Tracking + teams | ByteTrack vs BoT-SORT, ball gap-filling, two team methods | HOTA/MOTA/IDF1 and team accuracy reported | 10 |
| **M4** Pitch mapping | Keypoint model, homography, cut detection | Error in metres on held-out frames | 10 |
| **M5** Events | Possession, pass, interception; labelling tool | Precision/recall counts; 2-3 hand-labelled clips | 9 |
| **M6** Real-time engine | Multiprocess pipeline, batching, OpenVINO | Before/after FPS and p50/p95 table | 12 |
| **M7** Ship | Finished site, Docker Compose, public replay, README, video | One command runs it; replay link works | 8 |

## Evaluation protocol
| Stage | Data | Baseline → improved | Guard against misleading results |
|---|---|---|---|
| Detection | SoccerNet official test split | Pretrained → fine-tuned; 640 vs 1280 px | Split by clip; also check for shared matches. Ball reported alone. |
| Tracking | SoccerNet test clips, TrackEval | ByteTrack → BoT-SORT | Also run on true boxes, separating tracker error from detector error |
| Teams | Labelled player crops | Colour → embeddings | Report per match |
| Pitch | Held-out SoccerNet frames | Raw → smoothed | Report median, p95 and % of frames with no solution |
| Passes | SoccerTrack v2 test matches + hand-labelled clips | Nearest player → full rules | Tune on its validation matches only. Match within ±1 s, one-to-one. |
| Speed | Laptop, plugged in | Single process → each optimisation | Same clip, warm-up excluded, repeated runs |

**Leakage trap:** SoccerTrack v2's ball track is rebuilt *from* its pass labels. Using it as input when scoring passes would inflate the score, so pass evaluation uses only our detected ball.

**End-to-end delay** runs from when a frame is captured to when the browser draws it. Scripts write JSON to `eval/results/`, and the README table is generated from that. Unmeasured numbers stay `[TBD]`.

## Risks
| Risk | Mitigation |
|---|---|
| Ball missed (most likely) | Tiles, higher resolution, gap-filling. If recall stays poor, publish it as a limitation. |
| SoccerTrack access refused or unsuitable | Find out at M0. Fall back to another openly licensed clip or an own recording. |
| Not real time on the laptop | Smaller input, INT8, detect every Nth frame; report accuracy lost at each step. |
| Camera cuts | Detect by histogram change, reset tracks and homography. SoccerNet clips may lack cuts, so test on joined clips. |
| Free GPU limits | Small model, sample about 1 frame in 15, checkpoint often. |
| Docker on Windows can't reliably use Arc graphics | Docker uses CPU; speed numbers come from a native run. |

## Files
`src/matchtracker/{detection,tracking,teams,pitch,events,engine,api}/`, `tests/`, `eval/`, `configs/`, `scripts/`, `notebooks/`, `frontend/`, `docker/`, `docs/`, `.github/workflows/ci.yml`

## Verification
- **Every milestone:** `uv run ruff check .`, `uv run pytest`, and that stage's eval script.
- **CI:** lint and tests on CPU with small fixtures; no model downloads.
- **Final:** on a clean clone, `docker compose up` plays the sample clip with moving dots, events and possession; the public replay works; README numbers match a fresh eval run.

## Sources
- SoccerTrack v2: https://huggingface.co/datasets/atomscott/soccertrack-v2, https://github.com/AtomScott/SoccerTrack-v2, https://arxiv.org/html/2508.01802v1
- SoccerNet: https://huggingface.co/datasets/SoccerNet/SN-GSR-2025, https://github.com/SoccerNet/sn-gamestate, https://github.com/SoccerNet/sn-tracking
- Ultralytics OpenVINO: https://docs.ultralytics.com/integrations/openvino
