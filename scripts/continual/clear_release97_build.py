"""Rebuild one public simulated camera pair and its offline Python reviewer."""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import clear_release97_review as review
from .clear_release97_panel import ROOT, base, physics, sim, encode, clock

NAME = "clear-release.pyz"


def pack(entries):
    dst = BytesIO()
    with ZipFile(dst, "w") as z:
        for key, payload in sorted(entries.items()):
            z.writestr(ZipInfo(key), payload, compress_type=ZIP_DEFLATED)
    return dst.getvalue()


def clip(record):
    """Regenerate host-stamped images before annotation, not from numeric marks."""
    import cv2
    cv2.setNumThreads(1)
    params, camera, _ = base.source.play.practice.prepare("mjpg-same", 0)
    world = physics.Field(params[0])
    view = sim.Rolling(camera(0), world.start, batch=False, scene="drop")
    assert list(view.blade) == record["survey"]["blade"]
    result = dict(active=record["active"], table=[], wrist=[])
    entries, capture = {}, sim.envelope(record["home"], view.blade, view.start)
    for row in record["exchanges"]+[record["terminal_feedback"]]:
        now = row["sampled"]
        _, history = world.read(max(now, 0.))
        frames = view.take(now, history)
        sim.capture(capture, frames, now)
        for k, stream in (("table", view.side), ("wrist", view.arm)):
            timestamps = result[k]
            for stamp, image in stream.full.recent.items():
                if abs(stamp-record["active"]) > .31 or (timestamps and stamp <= timestamps[-1]["stamp"]):
                    continue
                key = f"{k}/{len(timestamps):03}.jpg"
                ok, raw = cv2.imencode(".jpg", image.bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                assert ok
                entries[key] = raw.tobytes()
                timestamps.append(dict(key=key, stamp=stamp))
        if row.get("wrote") or row.get("retained"):
            world.receive(row["ack"], clock.base.counts(row["issued"][:5], record["home"])[1:4])
    for k in ("samples", "marks", "table_processing", "onset"):
        assert capture[k] == record[k], k
    return pack(dict(entries, **{"frames.json": encode(result)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Need assertions")
    start = process_time()
    original = json.load(gzip.open(base.ROOT/"mjpg-0.json.gz"))["groups"]["ready"][0]["record"]
    record = json.load(gzip.open(ROOT/"mjpg-0.json.gz"))["groups"]["ordinary"][0]["record"]
    assert record == original and record["synthetic"]
    demo = clip(record)
    with ZipFile(BytesIO(demo)) as z:
        summary = review.timing(record)
        summary["clips"] = review.summarize(review.cameras(record, z))
    path = Path(__file__).parent
    files = {"__main__.py": Path(review.__file__).read_bytes(),
             "field_receipts.py": Path(review.reader.__file__).read_bytes(),
             "demo.json": encode(record), "demo.zip": demo,
             "page.html": (path/"clear_release97_page.html").read_bytes()}
    for name, payload in ((NAME, pack(files)), ("demo.json", encode(summary)+b"\n")):
        dest = ROOT/name
        if args.record and not dest.exists():
            with dest.open("xb") as out:
                out.write(payload)
        assert dest.read_bytes() == payload, name
    print("CPU", round(process_time()-start, 3), "clip", len(demo))


if __name__ == "__main__":
    main()
