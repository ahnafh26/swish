<img src="assets/icon.svg" width="64" height="64" alt="">

# swish

Watches NBA broadcast video, spots a three the moment it leaves the hand, and calls it IN or OUT while
the ball is still in the air.

```
pip install -r requirements.txt
python call.py game.mp4 --start 12:30 --end 13:00     # a video file
python live.py                                        # a game on your screen, drag a box around it
```

`call.py` writes `out/game.mp4` with the calls drawn on, and `out/game.json`. It needs ffmpeg on the path
and runs at about 10 frames a second. `live.py` keeps up with a game at normal speed on an RTX 3050 laptop,
about 0.07 s behind the picture. For that speed run `python scripts/make_fast.py` once. Some players
do not let their picture be read, then live.py says the picture is black.

## What the panel says

- **Released**: a frame or two after the ball leaves the hand, how often threes go in from there.
- **IN? or OUT?**, faded: the first read, about 0.1 s after the release. It can still change.
- **IN or OUT**, solid: the locked call. It comes as soon as the program is sure, and at the latest 0.3 s before
  the rim. Every three gets one and it never changes.
- **It went**: the real result, read from the net afterwards. Blank when unsure.

`--sure 70`, `80` (normal) or `90` sets how sure it has to be to lock early. No call uses a frame that comes
after it, `tests/test_engine.py` checks this.

`--at-release` locks the first read instead and never changes it. That is the fastest call, and a guess: 281 of
472 (60%) in the blind test, against 61% for always saying OUT. It said IN on 18 of the 472, and 5 of those went in.

## Results

Blind test: all 520 clean threes from eight games, drawn at random before any of their footage was downloaded.
The program was frozen in commit `b463336` and run once. It found 472 of the 520.

| | right | | 95% range |
|---|---|---|---|
| Always say OUT | 289 of 472 | 61% | 57-66% |
| First read, 0.1 s after the release | 281 of 472 | **60%** | 55-64% |
| 0.2 s after the release | 280 of 472 | 59% | 55-64% |
| 0.4 s after the release | 294 of 472 | 62% | 58-67% |
| 0.6 s after the release | 313 of 472 | 66% | 62-70% |
| **Locked call, every shot** | 348 of 472 | **74%** | 70-77% |
| ... the OUT calls | 220 of 275 | 80% | 75-84% |
| ... the IN calls | 128 of 197 | 65% | 58-71% |
| Only the calls it was sure of | 155 of 186 | **83%** | 77-88% |
| ... with `--sure 90` | 89 of 97 | 92% | 85-96% |

**Checked again on other games.** The same version on 601 threes drawn at random from the 2025-26 Celtics season and
the 2026 Knicks playoffs, none of them used before, 523 found:

| | right | | 95% range |
|---|---|---|---|
| Always say OUT | 327 of 523 | 63% | 58-67% |
| First read | 325 of 523 | 62% | 58-66% |
| **Locked call, every shot** | 365 of 523 | **70%** | 66-74% |
| Only the calls it was sure of | 180 of 218 | **83%** | 77-87% |

Both tests together: **713 of 995 locked calls right, 72%**, against 62% for always saying OUT, and 335 of 404 sure
calls, 83%. All of them are in [docs/blind_test_season.csv](docs/blind_test_season.csv).

Every clip, right or wrong, is in [docs/blind_test_2.csv](docs/blind_test_2.csv). The same test at the rim
itself gives 76%. The first version got 70% there
on its own [blind test](docs/blind_test.csv).

What this means:

- **The first read is instant but it is a guess.** It is no better than always saying OUT.
- **The call is earned in flight.** From about 0.6 s after the release it knows something, and it is at its best
  in the last third of the flight.
- **The sure calls are all OUT.** It can see a bad miss coming early. It is never that sure of a make.

### Why not at release?

The path really is fixed once the ball leaves the fingers. Measuring it is the problem. A make and a rim-out
can differ by a few centimetres at the rim, and in the first tenths of a second one camera sees a small blur and
can hardly tell how far away it is. Even on 19,355 threes measured in 3D by the cameras in NBA arenas, the first
0.2 s of flight do no better than always saying OUT. The shooter's body, arms and the nearest defender do not
help either. See [docs/notes.md](docs/notes.md).

A second attempt with 5,976 threes, video networks trained on the hands and the body, a teacher that saw the whole
flight and every shooter compared with their own usual form ended at the same place: 60.7% at the release, exactly what
always saying OUT gets.

### Famous shots

These are not part of the blind test. Fixes for camera flashes, for a ball lost against the crowd and for
reading the result were made while looking at them. The probability model never saw them.

| shot | first read | locked call | result |
|---|---|---|---|
| Kawhi Leonard v Philadelphia, 2019 | no call, it is a long two | no call | in, after four bounces |
| Damian Lillard v Oklahoma City, 2019 | OUT (39%) | OUT (42%) | **in, so the call was wrong** |
| Luka Doncic v Clippers | OUT (31%) | OUT (20%) | out |
| Stephen Curry v Oklahoma City, 2016 | not found | not found | in |
| Russell Westbrook miss | not found | not found | out |

With `--twos` Kawhi's shot reads OUT (47%) at first and is locked IN (58%) 0.28 s before the rim. That is a shot
it was not trained for, so take it as a nice result and not as proof.

Curry's shot is missed because the hoop is out of the picture when he lets go.

## How it works

1. YOLO11 models find the ball, the hoop, the players and everyone's joints. Another finds the court.
2. The wrists show the moment the ball leaves the hand, and whose hand it was.
3. The painted lines and the rim give the camera's position and direction, frame by frame.
4. A flight path with gravity, drag and backspin is fitted to the ball sightings.
5. 300 likely versions of that flight are simulated against the rim and backboard.
6. Small networks turn that into a chance. They learned from 19,328 tracked NBA threes, seen through a
   simulated broadcast camera, and then from 2,723 real broadcast threes.

## Limits

- Made for the normal sideline camera at 720p or better. Replays, close-ups and phone videos are skipped.
- The hoop has to be in the picture around the release.
- Threes only. Nearer shots are followed but not called: on 47 twos it was right 60% of the time,
  worse than always saying IN. `call.py --twos` calls them anyway. Long twos sometimes pass for threes.
- It misses about one three in ten, mostly when a defender hides the release.
- The first alert fires about once a minute with no shot behind it. It goes away and never becomes a call.

## Rebuilding it

```
python scripts/get_clips.py train more        # download the clips
python scripts/make_detector_data.py          # then make_court_data.py
python scripts/train_models.py ball           # then court
python scripts/cache_vision.py train more --joints
python scripts/replay.py train                # then more
python scripts/fit_release.py train           # then fit_result.py
python scripts/tracked.py get                 # then film 0/3, 1/3 and 2/3
python scripts/train_call.py
```

The label sets for the detector and the court model have to be downloaded separately.

## Credits

- Clips and labels: BARD and E-BARD by Gabriele Giudici and others, CC BY 4.0
- Tracked threes: [RNN_basketball](https://github.com/RobRomijnders/RNN_basketball) by Shah and Romijnders
- Court keypoints: dataset by sameer-prasad-koppolu on Roboflow, CC BY 4.0
- Detectors: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11, AGPL-3.0

No game footage is stored in this repository.

## Live watch mode

On Windows, open a game on the primary display and double-click Watch-Swish.cmd.
Select just the video and press Enter. Keep the Swish window outside the video.
Press Q in Swish to finish and write out/watch-YYYYMMDD-HHMMSS.json.
For a second monitor use python live.py --monitor 2 --log out/game.json.
For a replay use python live.py --video game.mp4 --log out/replay.json.
Use a readable sideline broadcast at 720p or higher. Protected players may show black.

The launcher now attempts every confirmed track, including shorter shots.
First reads can change until locked. Press M to flag a missed detection for review.
Manual flags and unmatched release hints are recorded separately because neither
is a verified attempt. The HUD counts detections, first reads, locks and lost tracks.
The model was trained on threes. All other ranges are experimental.

Run python scripts/coverage_live.py on the existing cached observations.
Across 1,121 labeled three-point attempts there were 995 first reads (606 right),
957 locks (686 right), 38 first-only attempts and 126 with no read. This measures
the earlier cached detector and excludes live processing lag. It does not validate
the new range limits or estimate performance on twos.

### Optional selective mode

Add --v7 to enable selective three-point calls. V7 uses the existing three-point model. It waits for two fresh observations within
100 ms, both at least 0.70 for IN or both at most 0.20 for OUT. It passes below
150 ms estimated flight remaining or when processing leaves less than 50 ms.
The estimate excludes display latency and can be wrong. The locked probability
stays fixed. Auto agreement counts matches with the net reader, which can make
errors. Check against independently labeled attempts before reporting accuracy.
Range tags are distance estimates. They cannot identify free throws, dunks or
the exact three-point line.

Run python scripts/v7.py with the local blind and season caches. On 995 eligible
shots V7 locked 379 (38.1%), correct on 330 (87.1%). IN was 69/88 and OUT was
261/291. Median estimated lead was 0.483 s before processing. The standard
engine actually locked 957 (686 correct) in this replay. This analysis omits
unlocked calls without substituting the last available prediction. These are
reused evaluation sets, so a fresh prospective test is still needed.

### Jump-shot coverage audit

The live HUD and session by_range field report locked and tracked attempts
separately for estimated distances below 3 m, 3 to under 5.9 m, and 5.9 m or more.
These bands are estimates. A layup cannot be identified reliably by distance
alone. Keep short tracks for review so a mislocated jumper is never silently
removed from the log.

Run python scripts/recovery.py and repeat with --long to test backtracking
across up to 0.6 s of lost flight instead of 0.4 s. Requires local cached
detections and poses. On the 126 previously excluded clips, the default
produced first reads in 83 clips and locks in 77. The longer search produced
first reads in 83 and locks in 80. Output rows increased from 135 to 138
including placeholders for clips without a track. Multiple tracks can be
different plays or duplicates. Do not credit a recovered shot until its release
is matched to the labeled attempt. The longer search remains experimental.

Coverage replayed with the live settings and the remembered camera spot
(python scripts/coverage_now.py blind, then season), on the same 1,121 reused threes:
1,086 tracked, 1,079 first reads, 1,041 locks, 739 right (71.0%). Most of the gain over
the 995 first reads above comes from counting tracks placed nearer than three range. There
are 87 of those, their 75 locks were right 46 times (61%, no better than always OUT), and
some may be another play. Tracks placed in three range went from 995 to 999.
Shots placed within 2 m of the rim are followed but not called.
