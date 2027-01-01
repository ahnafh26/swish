"""Recover source sequence keys without changing the existing training cache."""
import csv
import pickle
import numpy as np
from tracked import OUT, get, URL
from v2_data import rows


def game_id(name):
    suffix = name.rsplit("-",1)[-1]
    if not suffix.isdigit() or len(suffix) not in (8,10):
        raise ValueError(name)
    return suffix.zfill(10)


def main():
    path = OUT/"seq_all.csv.tar.gz"
    if not path.exists():
        import urllib.request
        urllib.request.urlretrieve(URL,path)
    arcs = get(path)
    with open(OUT/"arcs.pkl","rb") as f:
        old = pickle.load(f)
    for a,b in zip(arcs,old,strict=True):
        if (a["game"],a["make"])!=(b["game"],b["make"]) or not np.array_equal(a["p"],b["p"]):
            raise ValueError("Arc cache differs from source")
    games = {a["game"] for a in arcs}
    clips = {game_id(r["game"]) for r in rows()}
    print(len(arcs),len(games),len(clips),sorted(games & clips))
    with open(OUT/"sequence_index.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["cache_index","source_id","first_clock"])
        for i,a in enumerate(arcs):
            w.writerow([i,a["source_id"],a["clock"]])


if __name__=="__main__":
    main()
