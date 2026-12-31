"""Regenerate the CL2129 observations for a controlled second JPEG encoding."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from time import process_time
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from . import field_proof129_play as study
from . import ready_optics134_clip as media
from .ready_optics134_audit import ROOT, eye, pins, save

DEMO = (2, 3)
MATRIX = [[1., 0., 0.], [0., 1., 0.]]


def encode(item):
    return json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


class Capture:
    def __init__(self, record):
        self.active = record["active"]
        self.origin = record["exchanges"][0]["sampled"]
        self.zero = None if self.active is None else self.active-self.origin
        self.current = {}
        self.metadata = dict(active=self.active, table=[], wrist=[])
        self.compressed = {}

    def get(self, camera, stamp):
        return self.current[camera, stamp]

    def offer(self, view):
        import cv2
        for key, lens in (("table", view.side), ("wrist", view.arm)):
            entries = self.metadata[key]
            for stamp, image in lens.full.recent.items():
                self.current[key, stamp-self.origin] = image.bgr
                if (self.active is None or not self.active-.60 <= stamp <= self.active+6.5
                        or entries and entries[-1]["stamp"] >= stamp):
                    continue
                path = f"{key}/{len(entries):03}.jpg"
                ok, data = cv2.imencode(".jpg", image.bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                assert ok
                self.compressed[path] = data.tobytes()
                entries.append(dict(stamp=stamp, key=path))
        # Keep bounded raw windows, independent of the saved clip.
        if self.current:
            t = max(key[1] for key in self.current)-.9
            self.current = {k:v for k,v in self.current.items() if k[1] >= t}

    def pack(self):
        b = BytesIO()
        with ZipFile(b, "w") as z:
            for name, content in sorted(self.compressed.items()):
                z.writestr(ZipInfo(name), content, compress_type=ZIP_STORED)
            z.writestr(ZipInfo("frames.json"), encode(self.metadata))
        return b.getvalue()


def regenerate(room, row):
    name, i, scene = study.ROOMS[room]
    data = row["record"]
    record = dict(data, table_transforms=[[s["stamp"], MATRIX] for s in data["samples"]])
    p, world, view = study.second.setup(name, i, row["j"], scene)
    simulated = study.sim.envelope(record["home"], view.blade, view.start)
    capture = Capture(record)
    pictures = media.Pictures(capture)
    cues = eye.Cues()
    checks = list(row["checks"])
    turn = row["turn"]
    raw = []
    for step, line in zip(eye.reader.parse(record).steps,
                          record["exchanges"]+([record["terminal_feedback"]] if record["terminal_feedback"] else []),
                          strict=True):
        now = line["sampled"]
        q, history = world.read(max(0., now))
        frames = view.take(now, history)
        study.sim.capture(simulated, frames, now)
        capture.offer(view)
        o = step.observation
        assert o.frames == study.sim.shift(frames, capture.origin)
        if capture.active is None or now <= capture.active:
            pictures.add(o)
            for event in cues.see(o.time, o.blade, o.frames):
                parts, ok = pictures.raw(o, event)
                if event["kind"] == "descent":
                    expected = checks.pop(0)
                else:
                    expected, turn = turn, None
                assert expected["time"] == event["time"] and all(expected[k] == v for k,v in parts.items())
                assert ok == (now == capture.active)
                raw.append((event["read"], event["kind"], ok, parts))
        if line.get("wrote") or line.get("retained"):
            world.receive(line["ack"], study.active.base.counts(line["issued"][:5], record["home"])[1:4])
    assert not checks and turn is None
    for k in ("samples", "marks", "table_processing", "onset"):
        assert simulated[k] == record[k]
    return record, capture, raw


def compare(room, row, recording):
    record, capture, raw = regenerate(room, row)
    count = Counter(n=1, raw=len(raw), active=int(row["active"]))
    data = dict(room=room, offer=row["j"]+1, raw=raw)
    if not row["active"]:
        assert not any(a[2] for a in raw)
        count["inactive"] += 1
        return data, count
    clip = capture.pack()
    with ZipFile(BytesIO(clip)) as z:
        linked = media.Archive(record, z)
        checks = media.Pictures(linked)
        sample = []
        detector = eye.Cues()
        for o in eye.watches(eye.reader.parse(record))[0]:
            checks.add(o)
            for e in detector.see(o.time, o.blade, o.frames):
                try:
                    parts, ok = checks.raw(o, e)
                except media.Unavailable:
                    ok, parts = None, None
                sample.append((e["read"], e["kind"], ok, parts))
            if o.active:
                break
        assert [r[:2] for r in raw] == [r[:2] for r in sample]
        assert raw[-1][2] and all(not r[2] for r in raw[:-1])
        data.update(encoded=sample)
        count["candidates"] = len(sample)
        count["unavailable"] = sum(r[2] is None for r in sample)
        count["changed_values"] = sum(a[3] != b[3] for a,b in zip(raw, sample))
        count["changed_verdicts"] = sum(a[2] != b[2] for a,b in zip(raw, sample))
        count["same_first"] = int(next((r[0] for r in sample if r[2]), None) == raw[-1][0])
        count["early"] = int(raw[-1][1]=="descent")
        count["late"] = int(raw[-1][1]=="reversal")
        result = eye.review(record, z, pixels=True)
        assert all(e["image"]["result"] in ("seen", "withheld", "unavailable") for e in result["events"])
        if (room, row["j"]) == DEMO and recording is not None:
            save("demo.json", encode(record)+b"\n", recording)
            save("demo.zip", clip, recording)
            save("demo-images.json", encode(result)+b"\n", recording)
    return data, count


def main():
    import cv2
    cv2.setNumThreads(1)
    if not __debug__:
        raise ValueError("Use assertions")
    start = process_time()
    recording = "--record" in sys.argv[1:]
    pilot = "--pilot" in sys.argv[1:]
    totals, all_rows = Counter(), []
    paths = {ROOT/"inputs.sha256", Path(__file__), Path(media.__file__), Path(media.previous.__file__),
             study.ROOT/"files.sha256", study.ROOT/"inputs.sha256"}
    for i in range(4):
        if pilot and i != DEMO[0]:
            continue
        paths.add(study.ROOT/f"play-{i}.json.gz")
        for row in study.pilot.load(f"play-{i}")["groups"]["both"]:
            if pilot and row["j"] != DEMO[1]:
                continue
            data, count = compare(i, row, None if pilot else recording)
            totals.update(count)
            all_rows.append(data)
            print(i, row["j"], dict(count), round(process_time()-start, 2), flush=True)
    if not pilot:
        save("camera.sha256", pins(paths), recording)
        save("images.json", encode(dict(totals=totals, rows=all_rows))+b"\n", recording)
    print("CPU", round(process_time()-start, 3), dict(totals))


if __name__ == "__main__":
    main()
