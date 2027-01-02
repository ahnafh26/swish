"""Shadow pass filters. No outcome or post-lock observation enters either rule."""
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def flags(x):
    lock = x["calls"]["lock"]
    fresh = [r for r in x["rows"] if "stale" not in r and r["t"] <= lock["t"]]
    if not fresh:
        return False, False, False
    r = max(fresh, key=lambda r: r["t"])
    return r["angle"] < 35, abs(r["across"]) > 1.5, r["n"] <= 5 and r["rms"] > 1.5


if __name__ == "__main__":
    for name in ("shots_twos", "turnover_details"):
        with open(ROOT / f"data/{name}.pkl", "rb") as f:
            shots = [x for x in pickle.load(f) if "lock" in x.get("calls", {})]
        for i, rule in enumerate(("low angle", "wide", "sparse noisy fit")):
            rejected = [x for x in shots if flags(x)[i]]
            print(name, rule, len(rejected), "of", len(shots))
            if name == "shots_twos":
                print("correct lost", sum((x["calls"]["lock"]["call"] == "IN") == bool(x["make"])
                                          for x in rejected))
            else:
                for x in rejected:
                    print(x["path"], round(x["release"], 2))

