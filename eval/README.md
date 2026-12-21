# Evaluation protocol

Every number in the main README comes from a script in this folder. Each script writes JSON to
`eval/results/`, and the README is copied from that JSON by hand. Numbers that have not been
measured yet are shown as `[TBD]`.

## Rules for every evaluation
- **Splits are fixed before looking at results.** SoccerNet: the official train / valid / test
  splits, with 3 matches each and no match in two splits (`scripts/data_report.py` checks this).
  SoccerTrack v2: the official split, with validation 117093 and 132877, and test 128057 and
  132831.
- **Test data is never used for choices.** Early stopping uses SoccerNet valid. Settings such as
  tile size and frame stride were chosen on SoccerTrack validation match 117093.
- **Always compare against a baseline**, scored by the same script on the same frames.
- **Report results per match as well as overall.** Three test matches are only three samples of
  kits, stadiums and lighting.
- **Fixed seeds.** Training uses `seed: 0, deterministic: true`
  (`configs/detector_training.yaml`). GPU training is still not bit-exact across machines, so
  retraining gives slightly different weights. Scoring the same weights gives the same result.

## Detection on SoccerNet: `detection.py`
- **Data:** SoccerNet SN-GSR-2025 test split, 1 frame in 25 (1 per second), giving 1,470 images
  from 3 matches. Prepared by `scripts/prepare_detection.py`.
- **Metric:** COCO AP50 and AP50-95, from pycocotools. AP50 counts a box as correct when it
  overlaps a label by at least half (intersection over union 0.5). AP50-95 averages ten stricter
  thresholds, so it also rewards tight boxes.
- **People vs roles:** the pretrained COCO model only knows "person". So **people** (player,
  goalkeeper and referee merged into one class) is the fair comparison. Each role is also scored
  for our models.
- **Ball** is scored on its own, because it is tiny and much harder than people.
- **Run:** in `notebooks/train_detector.ipynb`, or locally:
  ```bash
  uv run --extra vision python eval/detection.py \
    pretrained_n_1280=weights/yolo26n.pt@1280 tuned_n_1280=weights/football_n.pt@1280
  ```
- **Limitation:** this scores whole 1920x1080 frames. The live pipeline cuts the panorama into
  tiles instead, which the next check covers.

## Detection on the SoccerTrack panorama: `panorama_detection.py`
- **Why:** the model trains on SoccerNet's TV-style camera, but the demo runs on SoccerTrack's 4K
  panorama. This checks that it still works there.
- **Data:** validation match 117093, 1 frame in 100, giving 60 frames.
- **Metric:** player recall, the share of labelled players found. Detections at confidence 0.25
  or higher (the tracker's threshold for a new track) are paired one-to-one with labels by the
  Hungarian algorithm. A pair counts if the boxes overlap at IoU 0.5 or more.
- **Ball detections per frame** is also reported. SoccerTrack labels no ball or referee, so false
  alarms cannot be scored. At most one ball per frame is real, so a higher count means more false
  alarms.
- **Run:**
  ```bash
  uv run --extra vision python eval/panorama_detection.py \
    pretrained=weights/yolo26n.pt tuned_n=weights/football_n.pt tuned_s=weights/football_s.pt
  ```

## Tracking on SoccerNet: `tracking.py`
- **Data:** every frame of SoccerNet's valid split (58 clips) and test split (49 clips), with 750
  frames each. Labelled people (players, goalkeepers and referees) are scored as one class. The
  ball is left out.
- **Saved first:** `notebooks/evaluate_tracking.ipynb` runs `scripts/cache_tracking.py` on Kaggle.
  This saves our detector's boxes (confidence 0.1 or higher, whole frame at 1280 px) and the camera
  motion for each frame. No images are saved. Trackers then run on any computer from these files.
- **Metrics:** TrackEval's HOTA (averaged over overlap thresholds 0.05 to 0.95), MOTA and IDF1, with
  boxes paired at IoU 0.5 for MOTA and IDF1. Clips are combined by adding their counts, as
  benchmarks do. `tests/test_tracking_metrics.py` checks the scores on cases worked out by hand.
- **Tuning:** `--tune` tries each tracker with `lost_frames` 15, 30 or 60 and `match_threshold`
  0.7 to 0.99, on valid only, processing 1 frame in 2. The highest HOTA wins; results are in
  `tracking_tuning.json`. The first grid stopped at 0.9, which won, so 0.95 and 0.99 were added
  before test was scored. 0.99 is close to the setting's natural limit of 1.
- **Test:** scored once with the chosen settings. Each tracker runs on our detections and on the
  labelled boxes, at every frame and at 1 in 2. BoT-SORT also runs without camera motion, to show
  what that part adds.
- **Run:**
  ```bash
  uv run --extra vision python eval/tracking.py --tune
  uv run --extra vision python eval/tracking.py
  ```
- **Limitation:** SoccerNet's camera is a moving TV camera. The demo's panorama is fixed, so these
  settings are not yet shown to be best there.

## Tracking on the SoccerTrack panorama: `panorama_tracking.py`
- **Data:** SoccerTrack v2's official split: validation matches 117093 and 132877, test matches
  128057 and 132831. Each is a 4-minute clip with boxes and IDs for the 22 players.
- **Saved first:** `--cache` runs the demo's tiled detector on 1 frame in 2 of each clip, searching
  only rows near the pitch (`roi_margin`). About 20 minutes a match on the laptop's CPU.
- **Candidates:** ByteTrack and BoT-SORT, each with the demo's settings and with the settings
  tuned on SoccerNet. Camera motion is off: the panorama never moves.
- **Scored as the demo runs:** people the pitch map places off the pitch are dropped first.
  Referees and linesmen are not labelled, so tracking them counts as false positives; this costs
  every candidate about the same.
- **Choice:** highest HOTA on the validation matches; test is only reported.
- **Run:** `uv run --extra vision python eval/panorama_tracking.py --cache`, then without `--cache`.

## Ball on SoccerNet: `ball.py`
- **Data:** SoccerNet valid (tuning) and test (reported), 1 frame in 2, from the saved detections.
- **Metric:** a frame's reported ball is correct if it lies within 2 ball widths of a labelled
  ball. Precision = correct / frames with a ball reported; recall = correct / frames with a
  labelled ball. Ball widths rather than pixels, so near and far balls are judged alike.
- **Methods:** `best_per_frame` (the most confident candidate; the baseline), `track` (candidates
  must lie near where the ball was heading), `track_and_fill` (also fills gaps of up to
  `max_gap` processed frames by straight lines, once the ball is seen again).
- **Tuning:** `start_score`, `gate_widths` and `max_gap` on valid by F1, with `max_gap` capped so
  the delay it adds stays under 1 s. Results in `ball_tuning.json`.
- **Run:** `uv run python eval/ball.py --tune`, then `uv run python eval/ball.py`.

## Teams on SoccerNet: `teams.py`
- **Data:** labelled player and goalkeeper crops from SoccerNet valid and test, 1 frame in 75
  (`scripts/cache_team_crops.py`). SoccerNet labels each player's team as left or right.
- **Method:** per clip, the two teams are learnt from the first 5 sampled frames and the rest are
  scored, as the live demo would see them. Which group is called "left" does not matter, so each
  clip is scored with the better of the two namings. Goalkeepers get the team that defends the
  goal they stand nearer, with each team's side learnt from where its players have been in the
  frames so far (docs/DECISIONS.md D24).
- **Baseline vs improved:** k-means on shirt colour (Lab median of the torso, grass removed) against
  k-means on SigLIP image embeddings. Also reported: accuracy after a per-track vote, and time per
  crop on the laptop, measured apart from the scoring run (warm-up, then the median of 3 passes
  over 256 crops), because the first full run was skewed by the laptop sleeping.
- **Also on the panorama:** `events.py` scores our team for every tracked box that overlaps a
  labelled SoccerTrack player, using the teams the alignment below provides.
- **Run:** `uv run --extra vision python scripts/cache_team_crops.py`, then `eval/teams.py`.

## Pitch mapping on the TV camera: `pitch_tv.py`
- **Labels:** SoccerNet gives pitch line points, not homographies. `scripts/prepare_keypoints.py`
  fits each frame's homography to its line points (and the labelled players' pitch positions,
  half weighted), keeps frames that fit within 0.5 m, and writes 33 pitch landmarks as YOLO-pose
  labels. `keypoint_labels.json` reports how well the fits match their own lines.
- **Model:** YOLO26n-pose, trained on Kaggle (`notebooks/train_keypoints.ipynb`), then a RANSAC
  homography from its confident landmarks. Frames whose image centre lands far off the pitch are
  rejected.
- **Metric:** on test frames, how far labelled players land from their labelled pitch positions,
  in metres (median and 95th percentile), and the share of frames with no homography.
- **Methods:** a homography fitted to the frame's own line labels (the reference); keypoints with
  the first, hand-picked settings (baseline); and keypoints with settings tuned on valid. The grid
  (`configs/keypoints.yaml`, `tuning`) covers the minimum keypoint confidence, the minimum number
  of keypoints, and how many frames a frame with no fit may keep the last one. The rule, fixed
  before running: the lowest valid 95th percentile among settings leaving at most 10% of frames
  unsolved. Test is scored once, with the chosen settings.
- **Cuts:** SoccerNet's clips are single shots: no colour change between consecutive frames
  exceeds 0.19. So each split's clips are joined end to end, and every join is a true cut; any
  other detection is a false alarm. A detection within 1 frame counts. The colour-change
  threshold is chosen on valid by F1, then scored on test. A first version took sudden jumps in
  the label-fitted homographies as cuts, but those were glitches in the fits, not cuts, so it was
  replaced.
- **Run:** `uv run python eval/pitch_tv.py`, after unzipping the notebook's `pitch.zip` into
  `data/` (`data/pitch/valid/`, `data/pitch/test/`).

## Passes and interceptions on SoccerTrack: `events.py`
- **Ground truth:** SoccerTrack labels touches (PASS, DRIVE, ...) over whole halves.
  `scripts/align_soccertrack.py` finds where each 4-minute clip sits in its half by sliding the
  clip's labelled players along the full-match tracking file until positions match. It also finds
  which clip ID is which player, and so their team. A labelled pass is a **pass** if the next
  touch is by the same team, an **interception** if by the other. Passes followed by a stoppage
  (out, goal) are left out.
- **Label clock:** the labels and the tracking file number frames differently. Where the file's
  ball was rebuilt from the labels (117093, 128057), it sits on the labelled player at one shift,
  which fixes the clock. Elsewhere (132877, 132831) the shift that puts our detected ball nearest
  the labelled player is used. Where both exist they agree within 3 frames. The source used is
  in `events.json` under `checks`.
- **Our ball only:** SoccerTrack's ball track is built from the pass labels, so it is never an
  input (docs/DECISIONS.md D4).
- **Inputs:** `--record` runs the demo's pipeline over each clip from the saved detections and
  keeps its messages in `data/replays/`. Events are found from those messages alone.
- **Metric:** a found event matches a labelled one of the same kind within 1 s, one to one.
  Precision, recall and F1, per match and combined.
- **Methods:** `nearest_player` (baseline: every change of the closest player is an event),
  `rules` (control radius, a minimum hold, a longest flight; tuned on validation by mean F1; the
  grid was widened once because the first choice sat on its edge), and
  `rules_labelled_players` (the same rules on the labelled boxes and teams, with our ball). The
  last shows how much our tracking and team errors cost.
- **Run:**
  ```bash
  uv run --extra vision python scripts/align_soccertrack.py --match 117093 132877 128057 132831
  uv run --extra vision python eval/events.py --record
  uv run --extra vision python eval/events.py
  ```

## Pitch mapping: `pitch_error.py`
- **Data:** the 65 hand-marked pitch points of match 117093.
- **Metric:** leave-one-out error in metres. Hide one point, fit to the rest, then measure how far
  the hidden point lands from its true position. Report the median, 95th percentile and maximum.
- **Baseline:** one plain homography, compared with the spherical lens model plus a homography.
- **Run:** `uv run python eval/pitch_error.py --match 117093`

## Speed: `speed.py` and `speed_matrix.py`
- **Hardware:** Intel Core Ultra 9 185H laptop (CPU and Arc integrated GPU), plugged in.
- **Method:** the full pipeline on match 117093 with the default stride of 2. The first 5 frames
  are skipped as warm-up, then 100 frames are timed. Reports per-stage p50 (median) and p95.
- **Configurations** (`configs/speed_eval.yaml`): PyTorch with frames read and detected on the
  main thread (the baseline, "serial"); the same with frames read in another process and the next
  frame detected while this one is tracked ("pipelined"); then OpenVINO FP32 and INT8 on the CPU
  and on the GPU.
- **Fair comparison:** `speed_matrix.py` runs every configuration as a fresh process, in 3
  interleaved rounds (each round runs all of them), and reports the median over rounds. A laptop
  slows down as it heats up, so back-to-back repeats of one configuration would favour whichever
  ran first. Every run is kept in `speed_matrix.json`.
- **Throughput** runs are offline: nothing is dropped, so every configuration does the same work.
  Frames per second is processed frames over wall-clock time, so stages that overlap count once.
- **Latency** comes from separate live runs: the video plays at its own pace, stale frames are
  dropped, and latency runs from when a frame is read to when its message is ready to send. It
  leaves out the 0.96 s the ball track waits for future frames, and the browser's drawing time.
  Offline runs report no latency, because frames read ahead wait in a queue.
- **Accuracy after export:** `panorama_detection.py` on test match 128057 (not used for INT8
  calibration) compares players found by the PyTorch, FP32 and INT8 models
  (`export_accuracy.json`).
- **Run:**
  ```bash
  uv run python scripts/export_detector.py --weights weights/football_n.pt
  uv run python eval/speed_matrix.py      # about 40 minutes
  ```
- **Caution:** laptop timings vary between sessions with temperature and background load. The
  same pretrained model measured 283 ms per frame one day and 346 ms the next. Only compare runs
  from one session.
