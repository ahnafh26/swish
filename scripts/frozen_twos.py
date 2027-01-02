"""Run the one-time frozen production replay only after all input checks pass."""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def fingerprint():
    paths = sorted((ROOT / "swish").glob("*.py")) + sorted((ROOT / "models").glob("*.npz"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


if __name__ == "__main__":
    from replay_twos import cached
    split = "twos_blind"
    test = cached(split)
    if len(test) != 20 or sum(map(len, test.values())) != 443 or set(test) & set(cached("twos")):
        raise SystemExit("Incomplete or overlapping evaluation games")
    if (ROOT / "data/shots_twos_blind.pkl").exists():
        raise SystemExit("Results already exist. Refusing to rerun the blind test.")
    frozen = fingerprint()
    print("Frozen production files", frozen)
    run("scripts/replay_twos.py", split)
    if fingerprint() != frozen:
        raise SystemExit("Production files changed during evaluation. Results invalid.")
    run("scripts/audit_twos.py", split)
