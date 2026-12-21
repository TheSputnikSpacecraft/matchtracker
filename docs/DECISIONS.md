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

## D16. BoT-SORT with SoccerNet-tuned settings on the panorama, without camera motion
**Why:** on SoccerTrack's validation matches it has the highest HOTA of four candidates (0.5012,
against 0.3658 for the previous ByteTrack defaults; `eval/results/panorama_tracking.json`). The
tuned settings matter more than the tracker: a long memory (60 processed frames) and accepting
weak overlaps, because players move far between processed frames. The panorama never moves, so
camera motion stays off and costs nothing.
**Caveat:** test match 132831 scores far lower than the rest for every candidate, so the tracker
is not the main cause there.

## D17. Search rows from each match's pitch points, not fixed rows
**Why:** fixed rows 120 to 824 were set on one match. In 132831, 2.88% of labelled players fall
outside them. The rows are now the hand-marked pitch points' range plus a 120 px margin, so they
follow each match's framing.

## D18. Ball: track in ball widths, fill short gaps, accept a delay
**Why:** a tiny ball is easily confused with heads, socks and spare balls. Requiring each new ball
to lie near where the ball was heading, measured in ball widths so near and far balls are judged
alike, keeps precision up. Filling gaps once the ball is seen again raises recall most (test F1
0.7765 against 0.7292 for the most confident candidate per frame; `eval/results/ball.json`).
**Cost:** filling needs the frames after a gap, so everything is shown (max_gap + 1) processed
frames late: 0.96 s. Longer gaps were capped at 1 s of delay during tuning.

## D19. Pitch keypoint labels from line fits, not a labelling tool
**Why:** SoccerNet labels pitch line points in every frame but not the camera. Fitting a
homography to those points (plus the labelled players' pitch positions) gives landmark labels for
thousands of frames for free. Frames whose fit misses their own lines by over 0.5 m are dropped.
**Risk:** fit errors become label noise; `keypoint_labels.json` reports how large they are.

## D20. Find passes from the frame messages, not inside the vision code
**Why:** the possession rules read only what the browser also gets (positions, teams, ball). So
the live demo, saved replays and the evaluation run the same code, and the rules can be tuned in
seconds on recorded messages instead of rerunning detection.

## D21. Fix SoccerTrack's label clock from the data, never assume it
**Why:** the labels and the tracking file count frames differently, and two numbering schemes
exist across matches. Assuming one put events 11 s off. Where the file's ball was rebuilt from the
labels, it pins the clock exactly. Elsewhere our detected ball fixes it (one number per match);
where both exist they agree within 3 frames (0.12 s).
**Risk:** using our ball to set the clock could flatter our scores slightly on those two matches,
so `events.json` says which source each match used.

## D22. Team votes over a recent window, not a track's whole life
**Why:** on the panorama, the live team labels were right for only 64% of tracked boxes, though
the kit model alone scored 87% per frame on the same boxes (match 117093, validation). Each
track used to be described 10 times and keep those votes forever; when the tracker moved an ID
onto another player, the old team stayed. Voting over the last 10 descriptions (0.8 s) raised
panorama team accuracy to 0.88 and 0.96 on the validation matches (`eval/results/events.json`).
**Cost:** each track is described every frame. For shirt colour that is under 0.1 ms a crop;
`describe_every` lets a slow describer run less often.

## D23. Shirt colour in proper Lab units
**Why:** OpenCV's 8-bit Lab stores lightness as 0-255 but colour as about 0-255 around 128, so
lightness counted 2.55 times too much and white shirts in shadow joined the blue team. Lab in
its own units (L 0-100) is what makes distances match how different colours look.

## D24. Goalkeepers by the goal they defend
**Why:** SoccerNet labels a team "left" or "right" by the goal it defends, and a keeper's half
matches it 98% of the time on the valid split. Giving a keeper the team whose players stood
nearer in the same frame was right only 58% of the time: when one team attacks, both crowd
into one half. Which team defends which goal is now learnt from where each team's players have
been over all frames so far. With this rule, keeper accuracy on the valid split rose from
0.58 to 0.86 (`eval/results/teams.json`).

## D25. Shirt colour, not SigLIP embeddings, for teams
**Why:** on SoccerNet, colour clustering labelled 0.87 of players correctly on the valid split
and 0.97 on test. SigLIP embeddings with the same k-means scored 0.68 and 0.67, and they cost
120-350 ms a crop on the laptop CPU, against under 0.5 ms for colour (`eval/results/teams.json`).
A likely reason, not measured: general image embeddings encode pose and background as much as
kit, so two clusters need not split by team.
**Rejected:** embeddings. A model fine-tuned to tell kits apart might beat colour, but it would
need team labels for every new match.

## D26. Live mode hands over the newest frame, not the oldest
**Why:** the first live reader dropped a new frame when its 3 slots were full, so the frames
processed were the ones waiting longest: in a test, each frame was 0.58 s old when processing
began. Now the consumer takes the newest frame waiting and drops the older ones, which keeps
that under 0.15 s (`tests/test_frames.py`). Evaluation mode still processes every frame.
**Cost:** none for the picture; dropped frames are counted in each message.

## D27. Keypoint homographies need 6 points, and are held for at most 0.5 s
**Why:** with the first settings (4 keypoints of confidence 0.5 or more), the median error on
SoccerNet test was 0.67 m but the 95th percentile was 23.3 m. Four points always fit some
homography exactly, so a wrong one cannot be told from a right one. A grid of settings was
tried on valid, choosing the lowest 95th percentile among those leaving at most 10% of frames
unsolved: at least 6 keypoints of confidence 0.3 or more, and a frame without a fit keeps the
last one for up to 12 frames. On test this cut the 95th percentile to 6.5 m at the same median
(`eval/results/pitch_tv.json`).
**Cost:** 25% of test frames still get no homography, against 9% on valid: the 10% limit did not
carry over to the test matches.
**Cut detection:** SoccerNet's clips are single shots, so cuts are tested by joining each split's
clips end to end. The colour-change threshold chosen on valid (0.15) found 40 of 48 joins on test
with 3 false alarms. The first test, which took sudden jumps in the label fits as cuts, measured
glitches in the fits, not cuts.

## D28. The demo runs OpenVINO on the Intel GPU, pipelined
**Why:** measured on the laptop, plugged in, 3 interleaved rounds (`eval/results/speed_matrix.json`):
the PyTorch CPU baseline processes 2.7 frames a second; OpenVINO FP32 on the Arc GPU with the
reader process and detect-ahead processes 12.9. Live, the video offers 12.5 frames a second (25 fps,
1 in 2), and that setup kept up: 3% dropped, median latency 185 ms.
**What each step gave:** INT8 helps most on the CPU (FP32 3.5 to INT8 5.8 frames a second); on
the GPU it gained 12% (12.9 to 14.5, pipelined). FP32 already keeps up live, so the demo keeps it
and avoids INT8's small change in ball detections (0.37 to 0.30 a frame on test match 128057,
`export_accuracy.json`; players found did not drop). Pipelining helps most when detection runs on the GPU, because the CPU is then
free for reading and tracking (8.0 to 12.9); on the CPU both compete for the same cores.
**Cost:** pipelining adds latency: each frame waits for the previous one's detection, so the
GPU's serial setup has the lower latency (156 ms against 185 ms) but drops 26% of frames.
**Docker** cannot reach the Intel GPU on Windows, so it runs on the CPU, where INT8 is the fastest
measured setup (7.6 frames a second, pipelined).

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
