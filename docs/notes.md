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
