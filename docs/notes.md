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
