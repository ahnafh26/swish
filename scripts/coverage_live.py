"""Count every labeled attempt, including missing tracks and unfinished calls."""
import pickle
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swish.engine import Engine, Shot
from swish.model import Model


def score(shots):
    model = Model.load()
    engine = Engine(model=model, bar=model.bars["80"], twos=True)
    first = locked = correct = initial = 0
    for x in shots:
        if not x.get("rows"):
            continue
        shot = Shot(0, 0, x["side"], x["dist"], None, None)
        for row in x["rows"]:
            engine._call(shot, dict(row, p=model(row)))
            if "lock" in shot.calls:
                break
        for key in ("release", "lock"):
            if key in shot.calls:
                right = (shot.calls[key]["call"] == "IN") == bool(x["make"])
                if key == "release":
                    first += 1
                    initial += right
                else:
                    locked += 1
                    correct += right
    print(len(shots), "attempts", first, "first reads", initial, "correct",
          locked, "locks", correct, "correct", len(shots)-first, "no first read")


if __name__ == "__main__":
    for name in ("blind", "season"):
        with open(ROOT / "data" / f"shots_{name}.pkl", "rb") as f:
            score(pickle.load(f))
