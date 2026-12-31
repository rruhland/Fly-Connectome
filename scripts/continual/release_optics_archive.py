"""CL1965. Additional offline observation checks on CL1954 and CL816."""
import argparse
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch

from . import field_cameras_cues as phase
from . import release_optics as optics, release_optics_score as score
from . import release_identity_images as source


class _Paired:
    def __init__(self):
        self.tracker = optics.Observer()

    def observe_frames(self, now, blade, frames):
        value = self.tracker.read(now, blade, frames)
        assert not value.opening and not value.cross
        return replace(value.strict, engage=value.paired)


def phases():
    ref = json.loads((phase.ROOT/"cues.json").read_bytes())
    rows = json.loads(gzip.decompress((phase.ROOT/"pairs.json.gz").read_bytes()))["rows"]
    output = {}
    for name in ("original", "A", "B"):
        for missing in (False, True):
            key = name+("_missing" if missing else "")
            results = {}
            for mode in ("mjpg", "proxy"):
                paired, strict = [], []
                for row in rows:
                    if row["phase"] == name:
                        params = row["times"], row[mode], missing
                        strict.append(dict(row, **{mode: phase.observe(optics.fv.Observer(), *params)}))
                        paired.append(dict(row, **{mode: phase.observe(_Paired(), *params)}))
                before = phase.report(strict, mode)
                assert before == ref["scores"][key][mode]
                results[mode] = dict(strict=before, paired=phase.report(paired, mode))
            output[key] = results
    return output


class _Capture(source.separation.Images):
    """Tap decoded frames without altering the historical simulator or marks."""
    def __init__(self, *args):
        super().__init__(*args)
        self.empty = None
        self.observer = optics.Observer()
        self.latest = {}
        self.used = set()
        self.blade = None
        self.held = []
        self.records = []

    def read(self, now, sample, overlay):
        def capture(k, stamp, image):
            overlay(k, stamp, image)
            if k:
                self.latest[stamp] = optics.Image(stamp, stamp+.001, image)
        if self.empty is None:
            ready = []
            for stream in self.streams:
                stream.index = -1
                view = stream.image(-1., lambda t: replace(sample(t), ball=None, fingers=None))
                stream.index = 0
                ready.append(optics.Image(-1., -.99, view))
            self.empty = tuple(ready)
        frames, sides, wrists = [], [], {}
        for row, wrist in super().read(now, sample, capture):
            face, stamp = row["face"], row["stamp"]
            if face and self.blade is None:
                self.held.append(face)
                if len(self.held) == 3:
                    self.blade = tuple(map(median, zip(*self.held)))
            w = wt = wd = None
            if wrist and wrist["ball"] and -.065 < wrist["stamp"]-stamp <= .05:
                wt, w = wrist["stamp"], tuple(wrist["ball"])
                wrists[wt] = self.latest[wt]
                wd = wt+.001
            frames.append(phase.Frame(stamp, stamp+.009, tuple(face[:2]) if face else None,
                                      tuple(row["ball"]) if row["ball"] else None,
                                      w, wt, wd, wt in self.used, None))
            if w:
                self.used.add(wt)
            sides.append(optics.Image(stamp, stamp+.009, row["image"]))
            yield row, wrist
        images = optics.Images(*self.empty, tuple(sides), tuple(wrists.values()))
        evidence = self.observer.read(now, self.blade, tuple(frames), images)
        self.records.append(dict(time=now, **score._history(evidence)))
        self.latest = {t: x for t, x in self.latest.items() if now-t < .2}


def _verify(row, model):
    capture = []

    def factory(*args):
        context = _Capture(*args)
        capture.append(context)
        return context

    with patch.object(source.separation, "Images", factory):
        run = source.generate(row["seed"], row["kind"], model)
    assert run["digests"] == row["digests"]
    assert json.loads(json.dumps(run["trace"])) == row["trace"]
    context, = capture
    assert len(context.records) == 30
    first = {g: next((r["time"] for r in context.records if r[g]), None) for g in score.GATES}
    return dict(seed=row["seed"], case=row["kind"], deadline=row["deadline"], first=first,
                history=context.records, digests=run["digests"])


def archive():
    rows = json.loads(gzip.decompress((source.ROOT/"marks.json.gz").read_bytes()))["fresh"]
    assert len(rows) == 112
    residual = source.scene.sim.play.desk.residual
    model = residual.fit(residual.pairs()[:4], False)
    result = []
    for row in rows:
        result.append(_verify(row, model))
        if row["kind"] == "swap0":
            assert result[-1]["history"] == result[-14]["history"]
            print("verified", row["seed"], flush=True)
    positive = ("drop", "retreat", "occluded", "nudge")
    categories = dict(genuine=positive, changed=source.FRESH[4:-1], identical=("swap0",))
    summary = {}
    for key, group in categories.items():
        entries = [r for r in result if r["case"] in group]
        summary[key] = dict(n=len(entries))
        for gate in score.GATES:
            starts = [r for r in entries if r["first"][gate] is not None]
            summary[key][gate] = dict(n=len(starts), timely=sum(
                r["deadline"] is not None and 0 <= r["first"][gate] < r["deadline"] for r in starts))
    return dict(rows=result, summary=summary)


def pins():
    calibrator = source.scene.sim.play.desk.residual.source
    csv = calibrator.SOURCE+"optical.csv"
    paths = [score.ROOT/"ARCHIVE.md", Path(__file__), phase.ROOT/"cues.json", phase.ROOT/"pairs.json.gz",
             source.ROOT/"marks.json.gz", calibrator.ROOT/"fast.json"]
    modules = (optics, optics.fv, phase, score, source, source.separation, source.previous,
               source.scene, source.scene.study, source.identity_gap, source.identity_gap.panel,
               source.scene.OPTICS, source.scene.sim.play.desk.residual, calibrator)
    paths.extend(Path(m.__file__) for m in modules)
    paths.extend([Path("scripts/continual/desk_marks.py"), Path("scripts/continual/field_receipts.py")])
    values = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in paths}
    values[csv] = sha256(subprocess.check_output(["git", "show", csv])).hexdigest()
    return values


def main():
    import cv2
    cv2.setNumThreads(1)
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    begin = process_time()
    data = dict(pins=pins(), phase=phases(), support=archive())
    assert data["pins"] == pins()
    path = score.ROOT/"archive.json.gz"
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    if args.record:
        with path.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    assert gzip.decompress(path.read_bytes()) == raw
    print(round(process_time()-begin, 3), data["support"]["summary"])


if __name__ == "__main__":
    main()
