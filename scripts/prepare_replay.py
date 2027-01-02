"""Prepare a constant-rate replay without changing the live capture path."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def prepare(source, output):
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(source)]))["streams"][0]
    rate = Fraction(meta["r_frame_rate"])
    if not 20 <= rate <= 61 or abs(rate - Fraction(meta["avg_frame_rate"])) > .02:
        raise ValueError("Expected constant 20-60 fps broadcast footage")
    # Take every other source frame on high-rate broadcasts. Never interpolate.
    vf = "scale=1280:720:flags=area"
    if rate > 45:
        vf = "select=not(mod(n\\,2))," + vf
        rate /= 2
    subprocess.run(["ffmpeg", "-nostdin", "-n", "-v", "error", "-threads", "4",
                    "-i", str(source), "-vf", vf, "-r", str(rate), "-an", "-c:v",
                    "libx264", "-threads", "3", "-preset", "ultrafast", "-crf", "0",
                    str(output)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
