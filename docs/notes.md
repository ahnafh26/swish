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
