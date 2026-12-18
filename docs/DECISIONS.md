# Decision log

Newest last. Each entry: what we chose, why, and what it costs.

## D1. Ultralytics YOLO, AGPL-3.0 repo
**Why:** fastest route to a fine-tuned detector with ONNX and OpenVINO export.
**Cost:** this repo must be AGPL-3.0. A company wanting closed-source use would need Ultralytics'
paid licence, or a permissively licensed detector such as RT-DETR.

## D2. Two datasets
**Why:** SoccerNet GSR has a moving camera with dense labels, so it gives the benchmark numbers.
SoccerTrack v2 is CC BY 4.0, so its video can be shown publicly, and it has pass labels.
**Cost:** two visual domains. A model tuned on one may do worse on the other, so report both.

## D3. OpenVINO first, TensorRT as a stretch
**Why:** the development laptop has an Intel Core Ultra 9 185H with Arc graphics and no NVIDIA GPU.
**Cost:** numbers are not comparable with NVIDIA benchmarks; always name the hardware.

## D4. Do not use SoccerTrack v2's ball track when scoring passes
**Why:** it is reconstructed from the pass labels themselves, so using it would leak the answers.
**Cost:** pass scores will look lower, because they include our own ball-detection errors.

## D5. Read SoccerNet zips by HTTP range request
**Why:** the splits are 9-11 GB zips. Reading a zip's index first lets us fetch single clips.
**Cost:** many small requests, so it is slower than a bulk download when a whole split is needed.

## D6. Drop old frames live, never in evaluation
**Why:** a live view must not fall further behind; an evaluation must be repeatable.
**Cost:** live accuracy can be lower than measured accuracy, so the drop rate is reported too.

## D7. Model the panorama as a sphere instead of using the dataset's distortion maps
**Why:** the lens has only two unknowns and inverts with a formula. Error is far lower than a plain
homography (`eval/results/pitch_error.json`).
**Cost:** it assumes one ideal sphere; the real image is stitched, so some error remains.

## D8. Detect on overlapping tiles
**Why:** shrinking the 4096 px panorama to fit YOLO's input made it miss distant players.
**Cost:** six tiles per frame make detection by far the slowest stage. M6 tackles this.

## D9. Process every second frame
**Why:** in a 12 s trial this gave no more ID changes than using every frame, at half the work.
Using 1 frame in 3 clearly broke more tracks, because players move too far between frames.
**Cost:** ball events shorter than two frames can be missed. M3 measures this properly.

## D10. One background thread for vision in M1
**Why:** it keeps the API responsive with little code. M6 replaces it with separate processes.
**Cost:** Python's GIL lets only one thread run Python code at a time, which limits throughput.

## D11. Train two model sizes, at 1280 px
**Why:** the ball is about 15 px wide in a 1920 px frame; at YOLO's usual 640 it would be 5 px. The
small model is more accurate and the nano model faster, so measure both before choosing.
**Cost:** larger inputs are slower to train and run.

## D12. Score detection with pycocotools, and people as one class
**Why:** it is the reference implementation of mAP. The pretrained model cannot tell a referee from a
player, so only a combined "people" score compares it fairly with ours.
**Cost:** the combined score hides role mistakes, so each role is also reported for our model.

## D13. Train on SoccerNet only, then check on the panorama
**Why:** SoccerTrack's boxes leave out the referee and ball. Training on them would teach the model
that referees and balls are background.
**Cost:** the demo footage looks different from the training footage. `eval/panorama_detection.py`
checks that the fine-tuned model is not worse there.

## D14. The demo uses the fine-tuned nano model for now
**Why:** on the panorama it finds as many players as the pretrained model (90.7% vs 90.8%), with
about a quarter of the false balls (1.78 vs 7.67 per frame). It is also as fast (2.57 vs 2.61
frames per second) and tells goalkeepers apart. The small model is better everywhere (95.9% recall,
ball AP50 0.424 vs 0.324) but runs at 1.00 frame per second on the laptop.
**Cost:** it gives up accuracy for speed. Revisit after M6: if OpenVINO makes the small model fast
enough, switch to it.

## D15. BoT-SORT with camera motion for moving cameras
**Why:** on SoccerNet's test split, processing 1 frame in 2, it scores HOTA 0.6012 against ByteTrack's
0.5238, and wins in each of the 3 matches. Most of the gain is the camera motion: without it, BoT-SORT
scores 0.5356. Between processed frames a TV camera moves far enough to break box overlap.
**Cost:** about 55 ms per frame to measure motion on the 4K panorama, where the camera never moves.
So the demo keeps `camera_motion: none`, and its tracker settings are unchanged until tracking is
measured on the panorama itself (SoccerTrack labels player IDs).

## Known issues to handle
- **Cut-off players (M4):** when the frame edge hides a player's feet, the bottom of the box is not
  the foot point, so the pitch position is wrong. Seen in SNGS-147 frame 1.
- **SoccerNet terms:** the Hugging Face repo is tagged GPL-3.0, which is unusual for video. Until
  clarified: research use only, and no frames or clips published here.
- **Few matches:** each SoccerNet split has only 3 matches (see `eval/results/data_report.json`).
  No match is in two splits, but thousands of test frames are still only 3 independent samples of
  kits, stadiums and lighting. Report results per match, not just overall.
- **Duplicate balls:** some frames have more than one ball label; M3 must handle this.
- **The panorama is curved (M1/M4):** SoccerTrack stitches several views, so straight pitch lines
  bend and one homography does not fit. Correct the distortion first, then fit; measure both.
- **Spare balls and bystanders (M2/M3):** SoccerTrack frames show loose balls and people beyond the
  touchline. Ignore detections that map outside the pitch.
- **Partial labels:** SoccerTrack's 4-minute clips have boxes for the 22 players only (no ball or
  referee), so ball and referee scores come from SoccerNet.
- **Referees on the panorama (M3):** the fine-tuned model labels SoccerTrack's referee as a player,
  because SoccerNet's referees wear different kits. Team clustering in M3 may separate the
  referee as the odd one out.
- **Trained weights can't be shared yet (M7):** they are trained on SoccerNet, whose terms are
  unclear, so a fresh clone runs with the pretrained model. Clarify the terms before publishing the
  weights or the Docker image.
- **Pass labels are not aligned to the 4-minute clips (M5):** event times refer to the full-half
  videos, and the clips' start times are undocumented. Find the offset, or cut from a half video.
