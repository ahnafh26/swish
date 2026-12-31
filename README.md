<img src="assets/icon.svg" width="64" height="64" alt="">

# swish

Watches NBA broadcast video and calls a jump shot IN or OUT while the ball is still in the air.

```
pip install -r requirements.txt
python call.py game.mp4 --start 12:30 --end 13:00
```

This writes `out/game.mp4` with the calls drawn on, and `out/game.json`. It needs ffmpeg on the
path. An NVIDIA GPU runs at about 10 frames a second; `--cpu` works but is slow.

## What the panel says

- **At release**: IN, OUT or TOO CLOSE, given about 0.17 s after the ball leaves the hand. It never changes afterwards.
- **Live**: the chance of going in, updated every frame. The first time it passes 70% either way, that call is locked.
- **It went**: the real result, read from the net afterwards. Left blank when unsure.

No call uses a frame that comes after it. `tests/test_engine.py` checks this.

## Results

Blind test: 240 three-point clips from six games that were never used for training or tuning.
The model was frozen in commit `5d14011` and run once. The shot was found in 211 of the 240 clips.

| | right | |
|---|---|---|
| Always say "miss" | 125 of 211 | 59% |
| Side picked at release, forced on every shot | 114 of 211 | **54%** |
| Side picked at the rim, forced on every shot | 148 of 211 | 70% |
| IN or OUT called at release | 12 of 15 | 80% |
| IN or OUT called before the rim | 91 of 120 | **76%** |
| ... the OUT calls | 77 of 97 | 79% |
| ... the IN calls | 14 of 23 | 61% |

Locked calls come 0.58 s before the ball reaches the rim (median). Every clip, right or wrong, is in
[docs/blind_test.csv](docs/blind_test.csv).

What this means:

- **It cannot call most shots at release.** Forced to pick then, it does no better than always
  saying "miss". It says TOO CLOSE on 93% of shots, and 15 calls are too few to trust the 80%.
- **It gets useful in flight**, as more of the arc is seen.
- **IN is harder than OUT.** 23 IN calls is a small sample, and 61% is not much to rely on.

### Why not at release?

The ball's path really is fixed once it leaves the fingers. Measuring it is the problem. A three
that goes in and one that rims out can differ by a few centimetres at the rim. In the first tenths of a
second one broadcast camera sees the ball as a blur about 25 pixels wide, and it can hardly tell how far
the ball is from the camera. That leaves an error of about 20 cm at the rim even late in the flight.

### Famous shots

These are not part of the blind test. Fixes for camera flashes, for a ball lost against the crowd and for
reading the result were made while looking at them. The probability model never saw them.

| shot | at release | before the rim | result |
|---|---|---|---|
| Kawhi Leonard v Philadelphia, 2019 | TOO CLOSE (44%) | no call | in, after four bounces |
| Damian Lillard v Oklahoma City, 2019 | OUT (25%) | OUT | **in, so the call was wrong** |
| Luka Doncic v Clippers | OUT (29%) | OUT | out |
| Stephen Curry v Oklahoma City, 2016 | not found | not found | in |

Curry's shot is missed because the hoop is out of the picture when he lets go.

## How it works

1. A YOLO11 detector finds the ball, hoop and players. A second model finds the court.
2. The painted lines and the rim give the camera's position and direction, frame by frame.
3. A flight path with gravity, drag and backspin is fitted to the ball sightings.
4. 300 likely versions of that flight are simulated against the rim and backboard.
5. A small model fitted on ten other games turns that into an honest probability.

## Limits

- Made for the normal sideline broadcast camera. Replays, close-ups and phone videos are skipped.
- The hoop has to be in the picture around the release.
- Tested on threes only. Shorter jump shots are called but not measured. Layups and dunks are ignored.

## Rebuilding it

```
python scripts/get_clips.py          # download the clips
python scripts/make_detector_data.py # then make_court_data.py
python scripts/train_models.py ball  # then court
python scripts/cache_vision.py train 40
python scripts/replay.py train
python scripts/calibrate.py          # then fit_result.py
```

The label sets for the detector and the court model have to be downloaded separately.

## Credits

- Clips and labels: BARD and E-BARD by Gabriele Giudici and others, CC BY 4.0
- Court keypoints: dataset by sameer-prasad-koppolu on Roboflow, CC BY 4.0
- Detectors: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11, AGPL-3.0

No game footage is stored in this repository.
