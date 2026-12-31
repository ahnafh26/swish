"""Download three-point clips from BARD (CC BY 4.0) and write clips/shots.csv.

Clips are split by game: every shot of a test game is held out.
"""
import ast
import collections
import concurrent.futures as cf
import csv
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://huggingface.co/datasets/GabrieleGiudici/BARD/resolve/main/"
# picked for the stars in them, before looking at any footage
TRAIN = """det-vs-gsw-0022400919 gsw-vs-mem-0022400366 gsw-vs-phi-0022400864
lac-vs-lal-0022400874 min-vs-phx-0022400873 mil-vs-cle-0022400374
den-vs-bos-0022400866 mem-vs-lal-0022401220 okc-vs-mia-0022400375
phx-vs-den-0022400402""".split()
TEST = """dal-vs-gsw-0022401228 det-vs-lac-0022400898 gsw-vs-nyk-0022400885
mil-vs-dal-0022400865 por-vs-phx-0022401219 uta-vs-tor-0022400905""".split()


def main(per_game):
    meta = ROOT / "data/bard"
    paths = list(csv.DictReader(open(meta / "dataset_paths.csv", encoding="utf8"), delimiter=";"))
    urls = list(csv.DictReader(open(meta / "dataset.csv", encoding="utf8"), delimiter=";"))
    assert len(paths) == len(urls)
    by_game = collections.defaultdict(list)
    for p, u in zip(paths, urls):
        acts = ast.literal_eval(p["actions"])
        assert p["actions"] == u["actions"]
        shots = [a for a in acts if a["action"] in ("2PT Shot", "3PT Shot", "Free Throw")]
        if len(shots) != 1 or shots[0]["action"] != "3PT Shot":
            continue
        if any(a["action"] in ("Block", "Foul") for a in acts):
            continue
        s = shots[0]
        title = urllib.parse.parse_qs(urllib.parse.urlparse(u["urls"]).query).get("title", [""])[0]
        by_game[p["urls"].split("/")[0]].append(
            dict(path=p["urls"], make=int(s["result"]), number=s["player"], color=s["color"], title=title))
    rows = []
    for split, games in (("train", TRAIN), ("test", TEST)):
        for g in games:
            pool = by_game[g]
            random.Random(0).shuffle(pool)
            rows += [dict(split=split, game=g, **r) for r in pool[:per_game]]

    def get(r):
        out = ROOT / "clips/bard" / r["path"]
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part")
            urllib.request.urlretrieve(BASE + r["path"], tmp)
            tmp.rename(out)

    with cf.ThreadPoolExecutor(6) as ex:
        for f in [ex.submit(get, r) for r in rows]:
            f.result()
    with open(ROOT / "clips/shots.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for s in ("train", "test"):
        m = [r["make"] for r in rows if r["split"] == s]
        print(s, len(m), "shots", sum(m), "makes")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
