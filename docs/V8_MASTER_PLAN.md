# Swish V8 master plan

**Decision.** Keep the current live model as the control. Build a second, independent release detector first. Test whether the existing flight model can benefit from better observations before spending GPU time on a new make-or-miss network.

**Product.** One ordinary sideline TV feed, real time on the RTX 3050. Cover live jump shots, including mid-range and threes. Preserve a separate breakdown for floaters and hooks. Log layups, dunks, free throws, replays and dead-ball attempts separately. Keep the first prediction, its timestamp and probability immutable. Display a provisional read and one immutable lock. Evaluate a first-read-only mode separately.

## 1. What the current evidence says

- In the 443-clip two-point holdout, 68 clips had no track, 23 had no track within 2.5 m of the recorded range, 29 matched without a first read and one got only a first read. That leaves 352 range matches, 323 first reads and 322 locks. Of those locks 214 were right (66.5%) against 162 for always OUT on the same shots. Only 214/443 (48.3%) got a correct lock. The jump-labeled subset got 191/285 locks right across 382 attempts. Range matching can select the wrong player or play.
- The latest production replay of 1,121 threes got 1,082 first reads, 1,044 locks and 746 right. That is 96.5% first-read coverage and 71.5% locked accuracy. Its clip matching rule differs from the two-point test. Neither measures uninterrupted gameplay.
- On 1,544 development twos the raised-arm exception added 11 correct locks but only three first reads. On threes it lost two first reads and five locks. Keep it experimental. The 80.4% pilot was a selected sample.
- More of the same threes, frozen video features, delayed locks and alternate shooter retries have already shown weak or negative returns. The 73.4% retraining result did not survive identical live routing and thresholds. See [experiment history](notes.md). The 16-minute Suns video was a highlights speed check.
- The old 443 clips are now an audit set. Never tune on them and call them fresh again. Archive the original split, thresholds, checkpoints and results. Distinguish unseen two-point games from games previously used in other experiments.

## 2. Research translated into decisions

1. [Hong et al., E2E-Spot](https://arxiv.org/abs/2207.10213) and [code](https://github.com/jhong93/spot) formulate precise event spotting. Train a release-time score per frame. A clip-level shot label cannot supervise the release timestamp by itself. Adapt the temporal window to past frames only.
2. [Lin et al., TSM](https://arxiv.org/abs/1811.08383) and [online implementation](https://github.com/mit-han-lab/temporal-shift-module/tree/master/online_demo) offer a cheap way to carry visual features forward. Compare an online, cropped version to a small temporal model over existing wrist and ball measurements. Measure on our laptop.
3. [BasketEvent](https://github.com/zhangyu2003/BasketEvent) separates candidate tracking and player-level events. Borrow the idea of retaining multiple candidate identities during ambiguity. Its heavy cleanup pipeline is unsuitable as a starting live dependency. [BARD](https://github.com/GabrieleGiudic/BARD) provides event and player labels for mining negatives. Deduplicate our existing clips before using any further samples.
4. [TrackNetV3](https://github.com/qaz812345/TrackNetV3) separates small-object localization and trajectory repair in badminton. Test a basketball-specific, trailing-window heatmap only on uncertain frames. Reject any reconstruction using future frames, full-video backgrounds or centered windows.
5. [Caio et al., basketball 3D localization](https://arxiv.org/abs/2309.03640) estimate a ball's ground projection using image context and calibration. [PnLCalib](https://github.com/mguti97/PnLCalib) refines sports camera poses with points and lines in soccer. Test court-specific geometry and camera uncertainty, acknowledging that TV calibration is estimated and can fail.
6. [Harmon et al.](https://arxiv.org/abs/1609.04849) use multiagent trajectories for shot probability. Try a compact defender and shooter motion prior at release. [Daly-Grafstein and Bornn](https://arxiv.org/abs/1808.04871) use optical tracking for shot depth, lateral error and entry angle. Use those quantities as training targets where reliable. Swish can only forecast them before arrival. Neither paper establishes 80% at release from one TV camera.

## 3. Work queue and decision rules

### A. Build the full-game scorecard first

- Inventory prior game IDs across training, development, demos, camera tuning and both shot types. Reserve new games before extracting frames. Start with three continuous development games and a separate final set of at least ten games spanning arenas and broadcast feeds. Expand if uncertainty is large. No split by random clips.
- Align official attempts with video using period, clock and shooter, then manually mark release, first rim contact or equivalent basket-plane crossing, outcome, visibility and cuts. Double-label a sample and adjudicate disagreements. Official logs provide no input at inference. Record off-screen attempts in the overall denominator and report visible attempts separately.
- Match predictions one-to-one to labeled releases by period and nearest time within 250 ms, with shooter review for ambiguity. Score release localization separately at two frames. Count duplicate, replay and no-shot alerts as false positives. Record attempts with no usable feed, no ball, no camera solution, wrong player, late lock and wrong call.
- Replay complete frames in presentation order. Bypass the existing label-assisted cache stopping rule in scripts/cache_vision.py. Stream a second time at normal speed through screen capture. Include capture, queue, inference and rendering time. Record displayed lead against actual rim time on the same playback clock.
- Test causality by changing every frame after the decision and asserting identical earlier outputs. Reset history on cuts. Keep official outcomes, later ball positions and automatic net reads out of predictors.

### B. First experiment — recover the release

1. Inspect 100 development misses and 100 matched controls from different games. Annotate ball visibility, wrist separation, nearest defender and first failure. Include passes, pump fakes, lobs, rebounds and whistle shots from continuous footage. Do not assume every missing track was an occlusion.
2. Compare current swish/release.py against a trailing 0.5 s temporal classifier on ball-to-wrist distance, vertical motion, visibility masks and rim direction. Score each plausible shooter. Keep the two best hypotheses for up to 200 ms, while allowing an immediate provisional read. Reject repeated events for the same possession and shooter.
3. Run in shadow mode. Start a second search only when the release detector fires and the normal tracker fails. Test a small hand/ball crop with online TSM only if the feature model misses visible releases. Record the extra compute and false alarms.
4. Advance if matched first-read coverage improves by at least two percentage points on development twos, three-point coverage falls by at most 0.5 points, false calls stay below one per ten live minutes and correct timely locks per attempt improve. Otherwise inspect failure counts before training more.

### C. Recover the ball and improve geometry

- For the remaining visible gaps test a five-frame crop centered on the last reliable ball position with camera motion removed. Predict a heatmap plus visibility. Downweight inferred points and propagate uncertainty to the existing flight fit. Never present an interpolated ball as observed.
- Test camera refinement separately using court intersections, rim and backboard reprojection residuals. Compare with current camera memory. Reset on camera changes. Measure center error on annotated frames, wrong-shooter rate, error in shot distance and downstream correct locks. Skip this branch if calibration is rarely the first failure.
- Run four paired replays with baseline, release detector alone, tracker alone and both. Keep only components with incremental benefit.

### D. Improve make-or-miss accuracy at equal timing

- Freeze the detector. Compare a context-only prior, existing physics, and physics plus context and fit uncertainty. Include defender distance, closeout speed, motion into the shot and shot distance. Use missing-value flags. Fit fusion and calibration exclusively on out-of-fold predictions grouped by game.
- Score at true release, +100, +200 and +400 ms and 300 ms before actual arrival. Report missed deadlines. Compare at identical lead time, coverage and matched shots. Track make recall, miss recall, log loss, calibration and accuracy against always OUT. No selecting only easy calls.
- Consider fine-tuning a small video model on release crops only if it beats the compact feature model on independent games. Do not repeat the frozen rim-video experiment. Profile batch-one latency and memory before scaling up.

### E. Ship or reject

Proposed targets are at least 95% first-read coverage and 75% correct timely locks among calls for each jump-shot group. Require at least 90% timely lock coverage, median displayed warning of 200 ms or more, at most 100 ms median processing delay and a reported p95. Count any post-arrival lock as late. Keep immediate accuracy separate.

Primary metric = correct on-time locks divided by all eligible attempts. At the proposed minimums 90% locked times 75% right yields 67.5% end-to-end success. Report both components and false calls per ten minutes. Compare paired changes with 95% intervals resampling whole games. Predeclare one candidate before the final test. If the gain is inconclusive, keep the baseline and collect more independent games. Publish the raw counts and failures for every game.

## 4. First deliverables

In order, commit the annotation schema and one-to-one scorer with duplicate and timing tests, a baseline scorecard for one continuous game, the development failure audit, and the shadow release detector. Only then choose the next training branch from measured errors. Keep the final games sealed until the model and deployment settings are frozen.
