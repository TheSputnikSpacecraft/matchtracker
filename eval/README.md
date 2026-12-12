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

## Pitch mapping: `pitch_error.py`
- **Data:** the 65 hand-marked pitch points of match 117093.
- **Metric:** leave-one-out error in metres. Hide one point, fit to the rest, then measure how far
  the hidden point lands from its true position. Report the median, 95th percentile and maximum.
- **Baseline:** one plain homography, compared with the spherical lens model plus a homography.
- **Run:** `uv run python eval/pitch_error.py --match 117093`

## Speed: `speed.py`
- **Hardware:** Intel Core Ultra 9 185H laptop, PyTorch on the CPU, plugged in.
- **Method:** the full pipeline on match 117093 with the default stride of 2. The first 5 frames
  are skipped as warm-up, then 100 frames are timed per stage. Reports p50 (median) and p95.
- **Run:** `uv run --extra vision python eval/speed.py --weights weights/football_n.pt`, which
  writes `speed_football_n.json`.
- **Caution:** laptop timings vary between sessions with temperature and background load. The
  same pretrained model measured 283 ms per frame one day and 346 ms the next. Only compare models
  timed back to back in one session.

## Not measured yet
Tracking (HOTA, MOTA, IDF1), team accuracy, pass precision and recall, and end-to-end delay all
arrive with milestones M3 to M6.
