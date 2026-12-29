"""The review UI with drawn faces and a pretend Frigate: to try the page, for its
tests and for the README screenshots. No camera, no model download, no real person.

    python -m scripts.demo            # http://127.0.0.1:8975
    python -m scripts.demo 9000
"""
from __future__ import annotations

import io
import sys
import tempfile
import time

import numpy as np

NAMES = ["Alex", "Sam", "Riley"]


class DemoFrigate:
    """Behaves like Frigate's face library: a trained crop moves to its person."""

    def __init__(self):
        self.faces = {"train": []}
        self.n = 0

    async def version(self):
        return "0.18.4-demo"

    async def list_faces(self):
        return {k: list(v) for k, v in self.faces.items()}

    async def list_person_names(self):
        return [k for k in self.faces if k != "train"]

    async def list_train(self):
        return []

    async def assign(self, fn, name):
        self.faces["train"].remove(fn)   # ValueError when Frigate no longer has it
        self.n += 1
        self.faces.setdefault(name, []).append(f"{name}-{1700000000 + self.n}.5.webp")

    async def delete_crop(self, fn, folder="train"):
        if fn in self.faces.get(folder, []):
            self.faces[folder].remove(fn)

    async def delete_crops(self, filenames):
        for fn in filenames:
            await self.delete_crop(fn)

    async def delete_person(self, name):
        self.faces.pop(name, None)

    async def fetch_crop(self, fn, folder="train"):
        return portrait(sum(map(ord, folder)) % 9, sum(map(ord, fn)))

    async def event_snapshot(self, event_id, *, bbox=True):
        return b""

    async def login_ok(self, user, password):
        return False

    async def aclose(self):
        pass


def portrait(who: int, seed: int, blurry: bool = False) -> bytes:
    from PIL import Image, ImageDraw, ImageFilter

    rng = np.random.default_rng(seed)
    skins = ["#f1c9a5", "#8d5a3b", "#e0ac7e", "#c68b59", "#ffdbc0", "#5c3a26", "#d9a066", "#f4d3b8", "#a86f45"]
    hairs = ["#2b1b12", "#111111", "#b5651d", "#4a2c14", "#d8b25c", "#1c1c1c", "#6d3b1b", "#8c8c8c", "#3a2417"]
    backs = ["#40586b", "#5a6b48", "#6b5140", "#4b4f6d", "#6a4b5c"]
    im = Image.new("RGB", (200, 200), backs[int(rng.integers(5))])
    d, dx, dy = ImageDraw.Draw(im), int(rng.integers(-10, 11)), int(rng.integers(-7, 8))
    d.ellipse((44 + dx, 24 + dy, 156 + dx, 172 + dy), fill=hairs[who % 9])
    d.ellipse((54 + dx, 46 + dy, 146 + dx, 178 + dy), fill=skins[who % 9])
    for x in (80, 120):
        d.ellipse((x - 7 + dx, 96 + dy, x + 7 + dx, 108 + dy), fill="#ffffff")
        d.ellipse((x - 3 + dx, 98 + dy, x + 4 + dx, 106 + dy), fill="#222222")
    d.arc((82 + dx, 122 + dy, 118 + dx, 150 + dy), 20, 160, fill="#9a4b45", width=4)
    if who % 3 == 1:
        for x in (80, 120):
            d.ellipse((x - 14 + dx, 88 + dy, x + 14 + dx, 116 + dy), outline="#20242a", width=3)
    im = im.filter(ImageFilter.GaussianBlur(6 if blurry else 0.6))
    out = io.BytesIO()
    im.save(out, "WEBP", quality=85)
    return out.getvalue()


def fill(store, frigate, sizes=(64, 41, 23, 12, 7, 4, 1, 2), seed=5):
    """Several people; the first three are known already, a few crops are junk."""
    rng = np.random.default_rng(seed)
    now = time.time()

    def unit(v):
        return (v / np.linalg.norm(v)).astype(np.float32)

    def crop(who, k, base, status="review", reason="unknown", person_id=None, blurry=False):
        t = now - float(rng.uniform(0.02, 20)) * 86400
        noise = rng.standard_normal(512)
        e = unit(base + noise / np.linalg.norm(noise) * float(rng.uniform(0.5, 1.0)))
        label, score = (NAMES[who], rng.uniform(0.6, 0.97)) if who < 3 and rng.random() < 0.4 else ("unknown", rng.uniform(0.2, 0.6))
        fn = f"{t - k % 3:.5f}-ev{who}x{k // 3}-{t:.5f}-{label}-{score:.2f}.webp"
        # crops of one event share the event id
        ev = f"{now - (who * 7 + k // 3) * 5000:.5f}-w{who}v{k // 3}"
        fn = f"{ev}-{t:.5f}-{label}-{score:.2f}.webp"
        cid = store.add_crop(frigate_id=fn, camera="", event_ts=float(ev.split("-")[0]), det_score=round(float(rng.uniform(0.7, 0.92)), 2),
                             blur_score=float(rng.uniform(8, 24) if blurry else rng.uniform(42, 68)), has_face=reason != "no_face",
                             embedding=None if reason == "no_face" else e, thumb=portrait(who, int(rng.integers(1e6)), blurry),
                             status=status, reason=reason, person_id=person_id)
        if status == "review":
            frigate.faces["train"].append(fn)
        return cid

    for who, n in enumerate(sizes):
        base = unit(rng.standard_normal(512))
        if who < len(NAMES):
            pid = store.get_or_create_person(NAMES[who])
            frigate.faces[NAMES[who]] = [f"{NAMES[who]}-{1690000000 + i}.5.webp" for i in range(6)]
            for k in range(4):
                crop(who, 900 + k * 3, base, "labeled", "manual", pid)
        for k in range(n):
            crop(who, k, base)
    for k in range(9):
        crop(k, 1500 + k * 3, unit(rng.standard_normal(512)), "auto_rejected", ("no_face", "too_blurry")[k % 2], blurry=True)


def main():
    import uvicorn

    from app.config import Config
    from app.db import Store
    from app.main import create_app

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8975
    cfg = Config(data_dir=tempfile.mkdtemp(prefix="bfr-demo-"), auth="none", blur_threshold=30.0)
    store, frigate = Store(cfg.db_path), DemoFrigate()
    fill(store, frigate)
    print(f"demo on http://127.0.0.1:{port}", flush=True)
    uvicorn.run(create_app(cfg, store, object(), frigate, run_ingest=False), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
