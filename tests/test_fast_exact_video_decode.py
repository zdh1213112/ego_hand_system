"""The future shared frame cache must preserve pixels for each source read policy."""
import hashlib
import cv2
import numpy as np


def test_cached_frame_requires_identical_decoded_pixels(tmp_path):
    video = tmp_path/'frame_identity.avi'
    size = (96,64)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 30, size)
    assert writer.isOpened()
    rng = np.random.default_rng(151)
    for _ in range(64):
        writer.write(rng.integers(0,256,(size[1],size[0],3),dtype=np.uint8))
    writer.release()
    wanted = (0,1,4,51,54,63)
    cap = cv2.VideoCapture(str(video))
    cached = {}
    for idx in range(64):
        ok, image = cap.read()
        assert ok
        if idx in wanted:
            cached[idx] = hashlib.sha256(image).digest()
    cap.release()
    # Current contour/alignment readers mix forward grabs and explicit seeks.
    for always_seek in (False, True):
        cap = cv2.VideoCapture(str(video))
        last = -1
        for idx in wanted:
            if always_seek or idx-last > 40:
                cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
            else:
                for _ in range(idx-last-1):
                    assert cap.grab()
            ok, image = cap.read()
            assert ok and hashlib.sha256(image).digest() == cached[idx]
            image[0,0,0] ^= 1
            assert hashlib.sha256(image).digest() != cached[idx]
            last=idx
        cap.release()
