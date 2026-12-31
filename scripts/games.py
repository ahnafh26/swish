"""Which games are for what. The blind games were drawn at random by name and
committed before any of their footage was downloaded.

    python scripts/games.py        # prints the split, and checks the draw
"""
import ast
import collections
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# first round: picked for the stars in them
FIRST = """det-vs-gsw-0022400919 gsw-vs-mem-0022400366 gsw-vs-phi-0022400864
lac-vs-lal-0022400874 min-vs-phx-0022400873 mil-vs-cle-0022400374
den-vs-bos-0022400866 mem-vs-lal-0022401220 okc-vs-mia-0022400375
phx-vs-den-0022400402""".split()
# the first blind test. Its results are known now, so it can only be trained on.
USED = """dal-vs-gsw-0022401228 det-vs-lac-0022400898 gsw-vs-nyk-0022400885
mil-vs-dal-0022400865 por-vs-phx-0022401219 uta-vs-tor-0022400905""".split()
# the second blind test: opened once, at the very end
BLIND = """cle-vs-chi-0022400886 den-vs-por-0022400371 mem-vs-nop-0022400923
min-vs-sas-0022401218 nyk-vs-nop-0022400384 phi-vs-uta-0022400433
sas-vs-mem-0022400863 uta-vs-was-0022400894""".split()


def threes():
    """Every clip with exactly one three and no block or foul, by game."""
    meta = ROOT / "data/bard"
    out = collections.defaultdict(list)
    paths = csv.DictReader(open(meta / "dataset_paths.csv", encoding="utf8"), delimiter=";")
    urls = csv.DictReader(open(meta / "dataset.csv", encoding="utf8"), delimiter=";")
    for p, u in zip(paths, urls, strict=True):
        assert p["actions"] == u["actions"]
        acts = ast.literal_eval(p["actions"])
        shots = [a for a in acts if a["action"] in ("2PT Shot", "3PT Shot", "Free Throw")]
        if len(shots) != 1 or shots[0]["action"] != "3PT Shot":
            continue
        if any(a["action"] in ("Block", "Foul") for a in acts):
            continue
        out[p["urls"].split("/")[0]].append((p["urls"], shots[0], u["urls"]))
    return out


def draw(names):
    return sorted(random.Random(2026).sample(sorted(set(names) - set(FIRST + USED)), 8))


def split(game):
    return "blind" if game in BLIND else "train" if game in FIRST + USED else "more"


if __name__ == "__main__":
    t = threes()
    assert draw(t) == sorted(BLIND), draw(t)
    n = collections.Counter()
    for g, v in t.items():
        n[split(g), "games"] += 1
        n[split(g), "threes"] += len(v)
    for k in ("train", "more", "blind"):
        print(f"{k:<6}{n[k, 'games']:>3} games{n[k, 'threes']:>6} threes")
