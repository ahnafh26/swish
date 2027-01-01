"""Extract Game Pulse ball records only for development games with local views."""
import gzip
import json
import zipfile
from pathlib import Path
import numpy as np
from v2_data import ROOT, rows
from get_season import records

BASE = ROOT/"data/tracked"


def main():
    if not (BASE/"clocks.json").exists():
        clocks = {f"{g}_{e}":[r["PERIOD"],r["MINUTES_REMAINING"],r["SECONDS_REMAINING"]]
                  for (g,e),r in records().items()}
        (BASE/"clocks.json").write_text(json.dumps(clocks))
    games = {r["game"].split("-")[-1].zfill(10) for r in rows(bard=False)}
    with zipfile.ZipFile(BASE/"pulse.zip") as z:
        for name in z.namelist():
            if not name.endswith("/tracking.jsonl.gz"):
                continue
            game = name.split("/")[-2]
            out = BASE/f"pulse_{game}.npy"
            if game not in games or out.exists():
                continue
            with gzip.open(z.open(name)) as stream:
                a = np.array([[r["period"],r["game_clock_ms"]/1000,r["timestamp_ms"]/1000,*r["ball"]["xyz"]]
                              for r in map(json.loads,stream) if r["ball"] and r["period"] and r["game_clock_ms"] is not None],float)
            if len(a):
                np.save(out,a)
                print(game,len(a),np.median(np.diff(a[:,2])),flush=True)


if __name__=="__main__":
    main()
