# Continuous replay scoring

Use one CSV and one log per video. Use unique IDs and absolute video seconds
from the start, including breaks. Mark the first frame clear of the hand and
the first contact with the rim or backboard, or crossing of the hoop plane.
Annotate from the video independently of Swish. Include missed shots.
Mark excluded attempts with eligible=0. Omit replay copies so duplicate
predictions remain unmatched. Use an independent review for ambiguous plays.
The following row is synthetic.

    id,period,shooter,kind,eligible,release,rim,result
    ex1,1,example,three,1,4.20,5.31,IN

Run python live.py --video VIDEO --hide --log out/session.json followed by
python scripts/score_game.py LABELS.csv out/session.json. Only use a complete
log from the same video. The scorer pairs releases within 250 ms on the video
timeline, maximizing matches before minimizing timing error. Period and shooter
are for manual review. Count late and unreported locks against overall coverage.
The reported timestamp is when the app consumes the call before printing.
Actual monitor presentation latency remains unmeasured.

## Washington at Toronto timing fixture

Use docs/was_tor_98.csv only on the following 31-second excerpt, with zero
at the first output frame. The original is a highlights edit. Do not infer
season or game accuracy from two makes. Frame annotations are manual, with
about one frame of uncertainty. The alley-oop dunk is excluded.

    ffmpeg -ss 98 -i clips/games/gemiy0LiVR0.mp4 -t 31 -vf fps=30000/1001,scale=1280:720:flags=area -an -c:v libx264 -preset ultrafast -crf 0 out/was_tor_98.mp4
    python live.py --video out/was_tor_98.mp4 --hide --log out/was_tor_98.json
    python scripts/score_game.py docs/was_tor_98.csv out/was_tor_98.json

To use the same annotations against the complete video, add --start 98
--duration 31 to the scorer. Only releases in that interval are included.
A lock withheld because the model judged it too late is counted separately
from a lock actually reported after contact. Review events near boundaries
manually because the interval filter uses the estimated release time.

## Decoding before a timing test

For constant-rate 16:9 clips where input lag builds up, run
python scripts/prepare_replay.py INPUT.mp4 out/prepared.mp4 and use
out/prepared.mp4 as the replay input. This requires FFmpeg with libx264.
The script writes a large 720p video-only copy, retaining even frames from
50/60 Hz footage. Keep ample free disk space. It rejects existing output
paths and inconsistent nominal vs average rates. That check alone cannot
guarantee a constant-rate source. This changes the image sampling and is a
separate replay condition. It does not accelerate live screen capture.
