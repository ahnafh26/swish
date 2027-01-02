"""Prepare blind inputs only. Never evaluate predictions or train on this split."""
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    subprocess.run([sys.executable, "-u", "scripts/" + script, "twos_blind", *args],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    with open(ROOT / "data/twos.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    blind = [x for x in rows if x["split"] == "twos_blind"]
    games = {x["game"] for x in blind}
    if len(blind) != 443 or len(games) != 20 or any(
            x["game"] in games for x in rows if x["split"] == "twos"):
        raise ValueError("unexpected draw or overlapping development games")
    run("get_twos.py")
    missing = [x for x in blind if not (ROOT / "clips/bard" / x["path"]).is_file()]
    if missing:
        run("get_twos.py")
    run("cache_vision.py", "--joints")
    count = sum((ROOT / "data/cache" / x["path"]).with_suffix(".pkl").exists() for x in blind)
    print(count, "of", len(blind), "blind inputs cached")
    if count != len(blind):
        raise SystemExit(1)
