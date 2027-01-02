import shutil
import subprocess

import cv2
import numpy as np
import pytest

from scripts.prepare_replay import prepare


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg required")
def test_high_rate_preparation_preserves_clock_and_even_frames(tmp_path):
    source = tmp_path / "input.mkv"
    output = tmp_path / "output.mp4"
    images = np.repeat(np.array([40, 220], dtype="uint8"), 64 * 36)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", "64x36", "-r", "60000/1001", "-i", "-", "-c:v", "ffv1", str(source)],
                   input=images.tobytes()*6, check=True)
    prepare(source, output)
    video = cv2.VideoCapture(str(output))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(30000/1001)
        for _ in range(6):
            ok, image = video.read()
            assert ok and image.shape == (720, 1280, 3)
            assert image.mean() < 80
        assert not video.read()[0]
    finally:
        video.release()
