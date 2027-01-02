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
