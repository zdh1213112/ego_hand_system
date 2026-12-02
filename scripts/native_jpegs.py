"""Recreate the native JPEG from its original camera exposure at the recorded quality."""
import atexit
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np

ARCHIVE = "native_frame_index.sqlite"
_encoded = Counter()


@atexit.register
def _log_encodes():
    if _encoded:
        print("native JPEGs encoded from source video", json.dumps(dict(_encoded)), file=sys.stderr)


def initialize(root):
    db = sqlite3.connect(root / ARCHIVE)
    try:
        with db:
            db.execute("CREATE TABLE images (path TEXT PRIMARY KEY, video TEXT NOT NULL, frame INTEGER NOT NULL, quality INTEGER NOT NULL) WITHOUT ROWID")
    finally:
        db.close()


class Writer:
    def __init__(self, root, quality):
        self.quality = quality
        self.db = sqlite3.connect(root / ARCHIVE, timeout=120)
        self.rows = []

    def add(self, name, video, frame):
        self.rows.append((name, str(video), int(frame), self.quality))

    def close(self):
        try:
            with self.db:
                self.db.executemany("INSERT INTO images VALUES (?, ?, ?, ?)", self.rows)
        finally:
            self.db.close()


class Reader:
    def __init__(self, root):
        self.root = Path(root)
        index = self.root / ARCHIVE
        self.db = sqlite3.connect(index.resolve().as_uri()+"?mode=ro", uri=True) if index.is_file() else None
        self.videos = {}
        self.last_jpeg = {}

    def names(self):
        return [row[0] for row in self.db.execute("SELECT path FROM images ORDER BY path")]

    def ordered_names(self):
        return list(self.db.execute("SELECT video, path FROM images ORDER BY video, frame"))

    def jpeg(self, name):
        if self.db is None:
            return (self.root / name).read_bytes()
        row = self.db.execute("SELECT video, frame, quality FROM images WHERE path=?", (name,)).fetchone()
        if row is None:
            raise FileNotFoundError(name)
        video, frame, quality = row
        previous = self.last_jpeg.get(video)
        if previous is not None and previous[:2] == (frame, quality):
            return previous[2]
        if video not in self.videos:
            cap = cv2.VideoCapture(video)
            if not cap.isOpened():
                raise OSError(video)
            self.videos[video] = cap, -1
        cap, last = self.videos[video]
        if last < frame <= last + 40:
            for _ in range(frame - last - 1):
                if not cap.grab():
                    raise OSError(f"Cannot advance {video} to frame {frame}")
        elif not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise OSError(f"Cannot seek {video} to frame {frame}")
        ok, pixels = cap.read()
        if not ok:
            raise OSError(f"Cannot read {video} frame {frame}")
        self.videos[video] = cap, frame
        ok, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError(name)
        _encoded[str((self.root / ARCHIVE).resolve())] += 1
        jpeg = data.tobytes()
        self.last_jpeg[video] = frame, quality, jpeg
        return jpeg

    def image(self, name, flags=cv2.IMREAD_COLOR):
        if self.db is None:
            return cv2.imread(str(self.root / name), flags)
        result = cv2.imdecode(np.frombuffer(self.jpeg(name), dtype=np.uint8), flags)
        if result is None:
            raise OSError(f"Invalid native JPEG: {name}")
        return result

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for cap, _ in self.videos.values():
            cap.release()
        if self.db is not None:
            self.db.close()


def archived_image(root, name, flags=cv2.IMREAD_COLOR):
    with Reader(root) as reader:
        return reader.image(name, flags)
