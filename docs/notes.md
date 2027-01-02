# What was tried

## Does the shooter's motion give the result away? No.

519 threes from 16 games, joints tracked in every frame, 20 measurements of the
motion (elbow, wrist, knees, lean, jump, time holding the ball, nearest defender).
Each game was scored by a model that never saw it. 0.5 is a coin flip, 1 is perfect.

| known at release | score (95% range) |
|---|---|
| shot distance only | 0.558 (0.51-0.61) |
| distance and motion | 0.567 (0.52-0.62) |
| distance and motion, 0.1 s before release | 0.520 (0.47-0.57) |
| ball flight, 0.17 s after release | 0.535 (0.49-0.58) |

No single measurement did better than shuffled results do by luck. So the motion is
not used for the call, only the hands, to see the ball leave them.

## Things tried that did not help

Scored on games left out, log loss, lower is better.

- Taking out each arena's bias, learned from makes earlier in the same game: 0.6495 to 0.6481, within noise.
- One camera position per game instead of one per shot: 0.640 to 0.649, worse. The position and the
  zoom solved for one shot make up for each other's errors.
- A network trained on clips alone: 0.675, against 0.650 for a straight-line model. Trained on tracked
  threes first, the same network gets 0.631.
- The shooter's joints, arms, drift and the nearest defender at six moments around the release, on 2,628
  shots: 0.50 to 0.52 for the first read, where 0.5 is a coin flip. Nothing there.
- The raw path of the ball next to the rim on top of the 26 numbers, and two other kinds of model: 0.799 to
  0.804 at 0.3 s before the rim. All of them agree, so the numbers already hold what can be seen.
- More clips: 1,572 to 2,628 shots moved that score from 0.800 to 0.803. It has levelled off.
- Filming the tracked threes with smaller errors or at 60 frames a second: between 0.736 and 0.750 against 0.737,
  and 0.55 to 0.57 in the first 0.3 s whatever the camera. A sharper picture does not move the early call.

## IN or OUT on every shot

2,628 threes from 52 games, each scored by a model that never saw the game. Always saying OUT is right on 58.3%.

| read at | right |
|---|---|
| first read, 0.10 s after the release | 58.4% |
| 0.2 s after | 57.8% |
| 0.4 s after | 59.2% |
| 0.6 s after | 64.3% |
| 0.8 s after | 69.7% |
| 0.3 s before the rim | 73.2% |

## What did help

Ranking score 0.3 s before the rim on games left out (0.5 is a coin flip):

| | score |
|---|---|
| Straight-line model, as in the first version | 0.722 |
| Trained on tracked threes first | 0.745 |
| and the ball lined up with the rim seen in the same moment | 0.783 |
| and both, with more clips | 0.800 |

The camera pose drifts by a pixel or two. That moved the ball against the rim by about 5 cm, which is
as much as the gap between a make and a miss. Lining every frame up with the rim it shows takes it out.

## When is the release seen?

Checked by eye on 20 random training shots where the alert fired, frame by frame. In 17 the alert came on
the first frame with the ball clear of the fingers, in one a frame early, in one a frame late. One was too
blurred to tell. Over all training shots the alert fires at all on about 90%.

## Does it cry wolf?

240 plays with no three in them, 35 minutes, from training games.

- Turnovers and fouls: 6 of 80 clips had a "three" called. By eye, five are real shots taken after the whistle
  and one is a fouled player falling with the ball in the air. No pass was called as a three.
- Free throws: none of 80 taken for a three.
- Two-pointers: 10 in 80 clips were placed beyond 22 feet. Long twos and the odd wrong shooter.
- The first alert, from the hands alone, fired 43 times with no shot behind it, a bit more than once a minute.
  It goes away by itself after half a second and never turns into a call.

## Live, a whole game video

76ers at Suns, 30 December 2026, the 16-minute highlight video played at normal speed on the laptop. Never used
for anything before. 26,187 pictures, 3.6% skipped, 75 ms behind the picture (median), 0.6 s at the worst 1%.

36 threes followed, none lost. The result could be read on 32: the locked call was right on 23 (72%). Highlights
show mostly makes, 23 of these 32, so always saying IN would have been right just as often. This is a test of speed and
of running unattended, the blind test is the one for accuracy.

## Calling it at the release, second attempt

The plan: five ideas to get from 60% to 80% at the moment the ball leaves the hand. 5,976 threes from 145 games,
2,725 of them new (Celtics season 2025-26 and Knicks playoffs 2026, 720p, 60 fps, results from the official shot
records). Every game scored by a model that never saw it. Ranking score: 0.5 is a coin flip, error about 0.008.
80% right would need about 0.87. Always saying OUT is right on 60.7%.

| what it sees, up to the release | ranking score | right |
|---|---|---|
| distance of the shot only | 0.533 | 60.7% |
| hands, body, wide picture: ready-made video network | 0.516, 0.516, 0.519 | 60.7% |
| the same with a video transformer (MViT v2) | 0.493, 0.506, 0.508 | 60.7% |
| network trained on these shots | 0.525 | 56.3% |
| ... with a teacher that saw the whole flight | 0.523 | 57.5% |
| 157 measurements of the shooter's form | 0.509 | 60.7% |
| the form against the shooter's own usual form | 0.491 | 62.1%, always OUT there 62.1% |
| **everything together** | **0.536** | **60.7%** |
| everything together, 0.1 s after the release | 0.522 | 60.7% |

One shooter at a time, form only, error about 0.03: Derrick White 0.534 (446 threes), Payton Pritchard 0.543 (391),
Sam Hauser 0.490 (350), Jaylen Brown 0.556 (274), Anfernee Simons 0.453 (228).

Is the test able to find anything? Yes. From the same pictures it can tell the distance (correlation 0.65) and the
arc of the shot (0.40, and 0.28 once the spot, camera and arena are taken out). What decides a three it can hardly
tell: long or short 0.055, left or right 0.021, error about 0.018.

More clips: a quarter of the games gave 0.505, half 0.515, all 0.523. That is a small rise, within two errors, and each
doubling adds about 0.01 at best. At that pace 100,000 clips would end near 0.56, far from what 80% needs.

Limits of this test: the release was found by a program (93% within 0.1 s on shots with a known time), about 15% of
the new clips were skipped, and of 12 new ones checked by eye one showed a defender instead of the shooter.
The transformer was used as it came, not trained on shots.

## V3 paired source-rate experiment

Run scripts/v3_source.py, scripts/v3_native.py, scripts/v3_compare.py and scripts/v3_transfer.py in order.
All 60 sampled sources measured 60 fps with no strong alternating duplicate pattern.
2,753 of 2,778 season clips had an eligible ball anchor and complete timing.
The 160 px grayscale crops use a fixed center near estimated release. The two CNNs
see the same 267 ms interval, 9 or 17 frames. The pretrained R(2+1)D model
uses 17 frames resized to 112 px, with only its final residual block and head trained.
Five game folds, one run each. Always OUT gets 62.66%.

| Model | Balanced training AUC | Adjusted accuracy | Adjusted IN calls | Make recall |
|---|---:|---:|---:|---:|
| CNN 30 fps | .524 | 62.66% | 0 | 0% |
| CNN 60 fps | .523 | 62.66% | 0 | 0% |
| Pretrained 60 fps | .499 | 56.67% | 647 | 23.44% |

Adjustment subtracts the training log class weight. These are development results.
The offline anchor time comes from a detector that uses later frames to locate
the attempt. No pixels after that estimate enter the crop, but the estimate can
miss true separation. This does not validate live release timing. No model promoted.

## Wrist timing and flight teacher

Run scripts/v3_timing.py on cached season tracks. On 427 matched shots the original estimate
agreed with fitted flight within 33.4 ms on 267 shots, wrist crossing with fallback on 198,
and a game-held-out correction on 268. Both wrist methods use a window around the existing
estimate, including later observations. This is offline annotation research. The fitted
reference is not a manual finger separation label. Keep the existing timer.

Run scripts/v3_distill.py on cached BARD trajectories and release MViT features.
Five outer game folds and four inner folds for training targets keep the teacher
from seeing games it labels. The teacher uses trajectory estimates through the end of
tracking. The student uses three frozen release views and a kernel ridge classifier.
On 3,198 development shots the flight teacher reached 71.0% accuracy (AUC .783).
Hard, half-soft and all-soft students reached 58.7%, 58.9% and 59.0% (AUC .492,
.498 and .506). The last predicted OUT on every shot, tying the baseline.
These are separate data from the season timing check. No live changes or new blind draw.

## Native contact audit

scripts/v3_contact.py draws 24 season crops with seed 773 and shows 11 frames
centered on the last native student frame. See contact_audit.csv for visual estimates
made without outcomes. A first clear gap was visible in 15 windows, median +2 frames
(33 ms). Four were ambiguous, two still appeared held and three missed the shot.
Visible daylight can lag physical release. These labels cannot establish fingertip timing.

scripts/v3_rise.py retained 5/15 clear windows with local optical flow.
scripts/v3_displacement.py retained 14/15 using detected ball rise and excluded
all three off-target crops. This small exploratory check needs independent validation.
On the 2,127 of 2,753 retained shots, the existing balanced 60 fps model scored
49.9% versus 62.1% always OUT, AUC .529. No retraining or live changes.

## Matched timing sweep

Run scripts/v3_windows.py, scripts/v3_sweep.py and scripts/v3_sweep_report.py in sequence.
2,127 filtered season threes from 85 games, same five game folds for every retrain.
Each input spans 17 consecutive 60 fps frames from a fixed 320 px square reduced to 80 px.
Shifted zero is a sensitivity check two frames after the old cutoff, based on 15 visible gaps.
It is not a per-shot annotation. Each row is a separate model trained once.

| End relative to original | Adjusted accuracy | IN calls | Make recall | AUC |
|---|---:|---:|---:|---:|
| Original | 60.4% | 99 | 4.0% | .495 |
| +33 ms | 59.3% | 228 | 10.5% | .494 |
| +83 ms | 60.0% | 164 | 7.4% | .502 |
| +133 ms | 59.7% | 287 | 14.6% | .492 |
| +183 ms | 58.8% | 267 | 12.3% | .484 |

Always OUT got 62.1%. All five paired 95% game bootstrap intervals for accuracy
minus baseline were below zero. These intervals condition on fitted predictions.
No live model update. The third blind set remains reserved.

## Release physics experiment

Run scripts/v3_physics.py then scripts/v3_sensitivity.py. On 3,198 development
shots from 60 games, release-only MViT embeddings predict distance, bearing,
launch angle and rim crossing offsets. Height is fixed at 2.65 m and spin uses
the default lift. Inverse flight determines equivalent velocities. These are
reconstructed targets, not sensor measurements. Training excludes 62 implausible
fits. Outer predictions retain all shots. Four inner game folds supply residuals
for 96 simulations per shot and calibration within each outer training set.

Raw simulation called IN twice, calibrated simulation zero times. Both got
58.97% right, tying always OUT. Calibrated AUC was .491. On 3,136 usable fits,
mean absolute errors were 0.30 m/s for speed, 3.28 degrees for angle, 17.7 cm
long/short and 7.0 cm sideways.

Offline diagnostic only, one deterministic trajectory per shot without residual
sampling or calibration. Accuracy was 42.6% with release estimates, 43.5% with
later angle substituted, 50.0% with later lateral offset, 60.9% with later depth,
63.7% with both offsets, and 64.3% with all later estimates. This checks the
simulator against noisy fitted targets. No future inputs went into release scoring.

## Subpixel center and apparent-size experiment

Run scripts/v3_edges.py, scripts/v3_depth.py and scripts/v3_depth_check.py in order.
600 development shots sampled with seed 314 across 60 games. No supervised training
or blind draw. Radial gradients returned usable measurements on 82.5% of sightings.
The radius residual removes constant offsets and uses camera pose, focal length and
fitted 3D depth. Four fits use identical tracks and simulation seeds.

| Time | Baseline median error | Center | Radius | Both | Both minus baseline, 95% game bootstrap |
|---|---:|---:|---:|---:|---:|
| 100 ms | 24.67 cm | 24.38 | 24.67 | 24.39 | -1.64 to +1.01 cm |
| 200 ms | 22.82 cm | 23.31 | 22.79 | 23.46 | -1.26 to +1.94 cm |
| 400 ms | 13.69 cm | 14.75 | 13.68 | 14.79 | +0.44 to +1.82 cm |

Depth reference is the later original fit, which shares measurements with the baseline
and can favor it. Scorable references numbered 595, 591 and 575. Actual outcomes were
scored on all 600. Combined raw simulation accuracy was 61.7%, 61.3% and 61.0%,
against 61.8% always OUT. These are early-flight development checks only.
No live changes.

## Synthetic transfer

Run scripts/v3_sim_transfer.py with and without --jitter. Each run generates
24,000 training shots and the same 4,000 independent synthetic tests. Inputs are
projected tracks with noise sampled from blurred JPEG ball patches, not full videos.
A multi-output network estimates velocity, angle, landing errors and make score.
Jitter adds approximate time, position and camera errors during training only.

Real scoring uses the same 1,944 of 3,198 development shots from 60 games with
complete 30 Hz tracks through 400 ms. Selection and release localization are
offline. The one-frame release input has no pre-release motion or shooter pose.
It cannot directly observe velocity. These results do not bound all video models.

| Time | Synthetic AUC | TV AUC | TV AUC with jitter training |
|---|---:|---:|---:|
| Release | .503 | .487 | .507 |
| 100 ms | .552 | .508 | .504 |
| 200 ms | .667 | .514 | .509 |
| 400 ms | .745 | .541 | .529 |

Both release models called every real attempt OUT (57.82%). At 400 ms
standard training scored 72.1% on simulations (70.3% always OUT), 56.89% on
TV. Jitter training scored 57.56% on TV. No live changes or blind evaluation.

## Motion fusion and sequential forecasts

scripts/v3_joint.py pretrains track encoders on 24,000 synthetic shots, then
fine-tunes the encoder and a projection of frozen release video features together.
Five game folds, three seeds, 1,944 complete broadcast tracks. At estimated release
motion alone and joint training both scored 54.1%, joint without pretraining 54.4%,
physics alone 57.8% (zero IN calls), always OUT 57.8%. At 400 ms joint reached
55.0%. Offline selection uses complete tracks. These are development results.

scripts/v3_history.py compares the latest flight estimate with up to five estimates,
using only rows at or before each cutoff. At 600 ms game-fold accuracy rose from
63.1% to 64.2%. scripts/v3_shadow.py checks the production predictor against the
history candidate on separate previously evaluated season clips. Shots without
an available row by each cutoff are omitted.

| Time | Current | History | Mean of probabilities |
|---|---:|---:|---:|
| 600 ms | 342/515 | 339/515 | 338/515 |
| 800 ms | 361/522 | 358/522 | 359/522 |
| Existing lock decision | 365/523 | 366/523 | 355/523 |

Lock timing is inherited from production. History lost three correct calls at
each early cutoff and gained one at lock with worse Brier score (.200 vs .197).
Keep production unchanged. Third blind draw untouched.

## Paired tracking supervision

scripts/v3_pair.py verified 19,360 cached SportVU arcs from 631 games against the
source archive. Zero overlap with 145 broadcast development games. Run
scripts/v3_arc_prefix.py for the raw 25 Hz test. On 19,239 sequences with at
least 21 points, game-held-out accuracy at 0/80/200/400/600/800 ms from the
first sample was 63.45/63.28/63.83/66.27/69.82/74.50%. Always OUT got 63.54%.
The first sample is not the instant of release. These are selected tracked arcs.

For the newer data, save the [Game Pulse ZIP](https://downloads.neilball.org/NBA-2025-26-Available-Tracking.zip)
as data/tracked/pulse.zip. See [archive description](https://www.neilball.org/p/nba-released-player-tracking-data-for-2025-26-season).
Run scripts/v3_pulse.py, scripts/v3_match.py, scripts/v3_paired_student.py.
50 games overlapped. Of 1,557 development clips, 804 had a unique rising arc
within 2 seconds and 5 feet of the event. Shifting clocks by +20 seconds yielded
16 candidates, a negative control rather than a measured false match rate.
These are event-level pairs, not frame-synchronized ground truth.

Five game folds and four inner folds. Targets were quadratic-fit velocities
at the first sample above 9 feet and peak observed height over five samples
spaced 200 ms apart. Release video alone at inference. The paired student got
502/804 (62.4%), 42 IN calls, AUC .484. Direct video and always OUT both got
514/804 (63.9%). No change to live predictions. No reserved games scored.

## Release streaks and player-specific temporal attention

Run scripts/v3_blur.py, scripts/v3_blur_eval.py and scripts/v3_player.py.
8,000 simulated crops for training and 1,000 for evaluation. Length MAE 2.15 px,
correlation .728. Unknown shutter duration precludes absolute speed measurement.
Real streak lengths have no ground truth here. On 2,753 native crops the blur-only
classifier scored 62.4% versus 62.7% always OUT. Its most confident 30% were all OUT.

Derrick White had the most eligible windows (452 attempts, 66 games). Five folds
by game. The small CNN and temporal transformer trained from scratch on 17 native
frames ending at estimated release. One run, identical game splits. Video alone
308 correct, blur alone 306, combined 305 and always OUT 309. The combined model
identified one of 143 makes. Ranking by absolute distance from .5, the top 136 and
226 predictions were all OUT, with 86 and 150 correct respectively.
This is an offline pilot using estimated release times. No live update.

## V4 offline ensemble

From the existing motion, blur, form, matched tracking and transformer caches run
scripts/v4_inputs.py, v4_physics.py, v4.py, v4_benchmark.py and v4_demo.py in order
(all under scripts). Local artifacts are under data/v4 and out/swish_v4.mp4.
The physics head learns fitted BARD offsets from release embeddings. Game Pulse
targets train auxiliary predictions. Shooter identity is supplied by clip metadata.
The player history uses training games and is not a chronological backtest.
Inputs include offline release and shooter localization. This model is not wired
into live.py. Outer five game folds and inner four game folds isolate training.

At 0.5, 1,722 of 2,753 correct across 85 games vs 1,725 always OUT. 3 correct
IN calls of 9, balanced accuracy 49.97%. At the training make rate threshold,
1,372 correct and 494 correct IN calls of 1,341. Dropping any one meta input
gave 1,720 to 1,723 correct. No promotion. The local pickle is the all-data
refit. The video uses held-out predictions, seed 42, six random examples then
two selected IN examples. Scores were reproduced exactly in a second fit.

On the RTX 3050, three prepared views through MViT and fusion took 163 ms median
and 170 ms p95 over 30 warm trials. Cached fusion alone took about 2.6 ms.
The demo schedules a fixed ten-frame delay at 60 fps. It excludes detection,
tracking, extraction, blur and pose processing and is not a live latency test.

## V5 offline specialists and reconstruction

With V4 caches available, run scripts/v5_quality.py, scripts/v5_recover.py,
scripts/v5.py and scripts/v5_gate.py in order. Local artifacts under data/v5
include recover.pt, model.pkl and game-held-out oof.npz. No live replacement.

The quality score combines ball size, confidence, detection count, sharpness
and contrast. Horizontal rim separation in ball widths groups projected views,
with a fallback for unseen groups. This is a proxy for perspective. Five frames
ending at estimated release feed a small mask and motion network. Its synthetic
generator projects 3D launches with a simplified pre-release acceleration ramp,
rotating seam and shutter blur. It does not simulate articulated hands.
12,000 training examples and 1,000 synthetic holdouts gave mean absolute center
errors of 0.49 and 0.64 pixels. Across 2,370 real detector pairs the correlations
with apparent motion were .44 horizontally and .18 vertically. Detector motion
is an imperfect proxy for velocity.

Same 2,753 development shots and nested folds as V4. V5 got 1,716 correct,
including 3 of 15 IN calls. V4 got 1,722 and always OUT got 1,725. The 826
highest confidence calls were all OUT (526 correct). The per-shot gate at
quality >= .7 and confidence >= .8 passed just one prediction through. This
does not support a selective accuracy claim. The blind draw remains unused.

## V6 measurement experiments

Run scripts/v6_precision.py and scripts/v6_pixels.py. On 10,000 synthetic shots,
changing speed alone with Gaussian noise of 0.05 m/s standard deviation gave
81.09% agreement with the clean simulator. At 0.075 m/s it gave 73.94%.
Elevation alone at 2 degrees gave 80.78%, azimuth alone at 1 degree 80.05%.
The optimistic linearized pixel test knows launch position, direction, lift
and camera. With 0.25 px noise it got 83.94% at 50 ms, with 0.5 px 73.96%.
One instantaneous center cannot identify velocity. These are not NBA results.

scripts/v6_camera.py carries a prior across earlier same-game, same-side possessions,
refitting pose on the last observation. Median line-fit residual over 202 eligible
clips went from 1.189 to 1.198 px. No production change. scripts/v6_replay.py
aligns two manually anchored angles of one long two by fractional flight time.
No calibration, triangulation or training labels are claimed from this pilot.

Run scripts/v6_inverse.py then scripts/v6.py after V5. A five-frame renderer
fits disk location, radius, projected velocity, exposure and a rotating stripe.
Stripe rotation is not validated backspin. On 512 synthetic holdouts horizontal
and vertical motion MAE fell from 1.05/1.04 to 0.41/0.56 px per frame.
Local ensemble and predictions are under data/v6. On the same 2,753 development
shots the nested V6 model got 1,716 right (62.33%), same decisions as V5,
15 IN calls with 3 correct. No blind evaluation or live replacement.

## Looking for more accuracy in flight

All scores are on development games left out of training, at the lock 0.3 s before the rim.

- Pictures of the last 1.2 s before the lock, a square around the rim and the whole court, through two
  networks that learned from human action videos (scripts/late_views.py, late_probe.py). On 2,720 threes they
  were right 58.2% alone, the same as always OUT. Added to the flight model they gave 71.5 to 72.3%, against 72.6% without.
  The networks were frozen, so one trained on basketball itself is not ruled out.
- Averaging the last 2 to 8 readings: 72.4 to 71.2%, against 72.6% for the last one alone.
- Locking at 0.15 s before the rim in place of 0.3 s: 73.3%.
- More threes (scripts/more_data.py): a quarter of the games gave 71.9%, half 72.3%, all 72.5%. With 496 threes
  from another season on top 72.4%. The flight model has learned what its inputs can tell.
- A second opinion on where the shooter stands, from the ball as it leaves the hand. On 600 twos it took the locked
  calls from 70.2 to 73.0%, on 500 threes from 69.1 to 67.6%. Kept for shots placed inside three range only. On clips
  not used to choose that: twos 153 to 156 of 223, threes 641 of 913 to 644 of 915. A small gain.

### Extra flight time on uncertain reads

Run scripts/adaptive_lock.py against the development predictions. Waiting until
0.15 s before the rim only for estimates within 15 points of 50% gave 1,956
correct calls in 2,715 locks versus 1,940 in 2,722 locks across 2,723 shots.
The paired 95% game bootstrap interval for the change in correct calls per
attempt was -0.30 to +1.54 percentage points, before accounting for trying
several margins. Keep the existing live deadline.

### Mid-range development coverage

Replay of all 1,544 development clips with the shipping model and position fix
matched 1,406 attempts by distance. 72 had no track, 66 had no track within
2.5 m of the recorded distance, 104 were placed inside 2 m and 12 had only a
first read. The model locked 1,290 calls and got 911 right (70.6% of locks,
59.0% of scheduled attempts). The 1,338 labels containing "jump" had 1,143
first reads and 800 correct locks out of 1,133. These are clip metrics.

Of the 104 near-rim exclusions, 18 were officially at least 3 m away. In
scripts/near_flight.py, requiring 0.8 s of predicted flight after observing
at least 0.2 s of the shot would have called 40 of the 104, including 12 of
the 18 longer shots. Only 22 of 40 were correct. Do not ship this override.

### Mid-range candidates under live routing

scripts/compare_twos.py --explore uses the same thresholds for all candidates
and retains the three-point model when the estimated range is at least 5.9 m.
On 1,391 development attempts with usable, retained tracks the original got
908/1,284 locks right. The main candidate got 916/1,277, the loosely anchored
candidate 910/1,278, and the tightly anchored candidate 918/1,283.
All paired 95% game bootstrap intervals for changes per attempt include zero.
These exploratory scores exclude 153 development attempts. The 73.4% result
from train_twos.py used different thresholds and did not apply live routing.
Keep the current model for the frozen production benchmark.

### Occluded releases on development clips

scripts/raised_arms.py independently resets the camera for each member of
each pair. The difficult group comprises 138 previous unmatched attempts.
The control group is 120 randomly selected previously matched attempts.
A match is the last track within 2.5 m of the labeled shot distance.
Extra tracks include other plays and cannot be treated as confirmed errors.

| Group and variant | Matched | Locked | Correct | Extra tracks |
|---|---:|---:|---:|---:|
| Difficult, original | 1 | 1 | 1 | 64 |
| Difficult, raised arms | 10 | 9 | 7 | 58 |
| Difficult, alternate shooter | 3 | 3 | 3 | 65 |
| Controls, original | 119 | 107 | 81 | 10 |
| Controls, raised arms | 119 | 107 | 86 | 10 |
| Controls, alternate shooter | 117 | 104 | 79 | 12 |

The alternate shooter fallback lost control matches and added extra tracks.
The raised-arm variant allows a ball near the top of a player box only within
200 ms of a hand-release signal. It still rejects overlapping torsos.
Run scripts/validate_arms.py for the larger chronological comparison. The
enriched difficult group cannot estimate average live-game accuracy.

### V8 replay timing audit

See [scoring and fixture setup](game_scoring.md). The available Washington
at Toronto video is 1,015 seconds of edited highlights, not a full game.
The original 1080p AV1 run on this laptop accumulated 105.49 s median lag.
It found 68 tracks and produced no calls. It shared CPU time with some
annotation work. On a separate eight-second sample under load decoding and
duplicate checks took 9.51 s for AV1 and 1.54 s for the prepared H.264 clip.

For the full prepared 720p replay the app processed 29,678 frames, skipped
538 and had 2 ms median input lag, 36 ms median total lag and 162 ms p95
total lag. It found 80 tracks, 59 first reads and 58 locks. The net reader
agreed on 28 of 43 automatically resolved locks. It reported 34 makes on
those 43, so always IN would agree more often. This highlights selection
bias and is not ground-truth accuracy. Codec, sampling and load all changed.

Manual review of video seconds 98 to 129 found two made threes and one
excluded dunk. In the prepared full replay both eligible shots got a first
read. Washington locked IN 218 ms before the annotated rim time. Toronto's
track was lost before lock. Two unmatched OUT calls occurred at 117.117 s
(transition away from the basket) and 124.458 s (lob to the dunker).
In the separately trimmed replay both shots locked, only one correctly,
with one unmatched call. Preserve these as development failure cases.
Timing uses app reporting and excludes display latency. Keep full history
and replay speed fixed when comparing changes.

A proposed rule to reject every first-frame lock without a release hint
would suppress 12 calls in this video, including correct calls according
to the net reader, and would leave the lob error. Prefer a shadow test
using direction and receiver motion with independent negative labels.

### V8 past-only recognition checkpoint, January 2

All experiments below use development clips. The detector receives frames in
chronological order. Range matching uses the label only for scoring and
takes the last track within 2.5 m. This can reward a misplaced detection
of another play. The detector cannot see the label. Existing caches can
stop early after a result. Do not infer continuous-game performance.

On the 72 originally untracked clips, scripts/probe_release.py with fresh
camera state reached a candidate shooter in 37 cases without fitting a
track. Another 20 had neither a release hint nor a fit attempt. Twelve
had a hint without reaching a camera view during the search, and three
reached a view without a fit attempt. These are deepest stages, not causes.

scripts/bridge_release.py retries after hand separation using four observed
ball points over at least 120 ms, gaps up to 180 ms and motion toward the
rim. --drive separately shortens the stance history on inward moves. It
recovered only four first reads on the hard sample versus nine with the
bridge, so it was dropped. --hand adds a retry from the ball ray at an
assumed release height if the foot-based fit fails. No future sightings
are inserted into either fit.

Run scripts/bridge_full.py with and without --hand, then scripts/compare_bridge.py
data/bridge_full.csv data/hand_full.csv. Counts for 1,544 clips across 65 games
with camera memory follow.

| Rule | Range matches | First | Locked | Correct | Tracks |
|---|---:|---:|---:|---:|---:|
| Production | 1406 | 1302 | 1290 | 911 | 1577 |
| Bridge | 1415 | 1315 | 1303 | 928 | 1579 |
| Bridge plus hand | 1417 | 1317 | 1305 | 931 | 1581 |

The combined rule gained 17 first reads and lost two. Only two more clips
had any track. The first-read gain was 0.97 points (paired game bootstrap
95% interval 0.45 to 1.55), below the two-point gate. On 1,338 labels
containing jump, correct locks rose from 800/1133 to 818/1147. No change
ships. A numerical overflow warning occurred in the existing robust fit
during replay. No clip exceptions were recorded.

scripts/negative_bridge.py ran all three rules on the same 80 development
clips (12.12 minutes). All gave identical per-clip counts, totaling 32 locks
in 31 clips. Of these, 21 locks were on 47 foul clips and 11 on 33 turnover
or steal clips. These labels do not settle whether a shot was visible.
scripts/negative_review.py creates out/negative_review.csv. Next review
the ten flagged turnover or steal clips first, mark pass versus release
and examine whether receiver-directed motion can reject lobs without losing
floaters. Keep the frozen two-point holdout out of this work.

### V8 morning review, Jan 2

Run scripts/hand_intervals.py on data/hand_full.csv. In 10,000 paired
resamples of 65 development games, first reads and locks each improved
0.97 percentage points (95% percentile interval 0.44 to 1.55). Correct
locks per attempt improved 1.30 points (0.56 to 2.07). These are clip
matches without verified display deadlines. Keep HandOrigin experimental.

After scripts/negative_review.py, run scripts/turnover_details.py once
to create data/turnover_details.pkl, then scripts/pass_audit.py.
Replaying ten flagged turnover/steal clips reproduced all 11 locks.
Sampled frames around each estimated release showed mixed actions,
including apparent jumpers (MIL-DAL 383) and traffic near the basket.
Do not count all 11 as passes. There was no whistle adjudication.

Using the latest fresh fit through lock, angle below 35 degrees flagged
3/11 but cost 12/1290 development two-point locks including six correct.
Absolute lateral error over 1.5 flagged zero and cost two locks. Several
suspect tracks had only five observations and large fit errors. A post hoc
rule (n <= 5 and RMS > 1.5) flagged 3/11 and cost zero development locks.
Visual review showed a transition pass (MIN-PHX 294 at 5.60 s), perimeter
ball movement (OKC-MIA 356 at 0.57 s) and a contested baseline possession
(OKC-MIA 55 at 7.60 s). No clear jump release in those windows. Review
frames after release were for interpretation only. Two flags share a game.

Freeze this rule for a separate shadow check on annotated continuous
possessions including threes and short shots. Measure whether waiting for
another observation preserves timely locks. No independent validation yet.
Only highlights were available for extended playback. Full-game recall,
false calls per ten live minutes and on-release accuracy remain unverified.
No live changes or frozen holdout runs. All 73 tests passed.
