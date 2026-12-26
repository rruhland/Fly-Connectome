"""CL1428 follow-up. Hide contact but leave upper support in the wrist view."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import cv2

from . import wrist_support_images as render, wrist_support_score as score

ROOT, optics = render.ROOT, render.optics


def repeat(cache, old, model, cost):
    seed = old["seed"]
    novel = seed >= 142801
    i = seed-(142801 if novel else 142301)
    images, log, empty = {}, [], []
    background = optics.background

    def wall(wrist):
        if novel and wrist and i & 2:
            return render.scene.texture(14280+i)[:640, :480].copy()
        return background(wrist)

    class Record(optics.Stream):
        def image(self, stamp, sample):
            if not self.wrist or stamp <= -1.:
                return super().image(stamp, sample)
            if not empty:
                empty.append(render.calibration(self.rig, self.sensor, seed, sample))
            top = sample(-1.).fingers+.030*optics.UP

            def partial(t):
                f = sample(t)
                return replace(f, fingers=top) if t > 0 else f

            images[stamp] = super().image(stamp, partial)
            return images[stamp]

    with (patch.object(render.slow.base, "FIRST", seed-9*(i % 2)), render.slow.capture(log, True),
          render.panel.host.delivery(cost), patch.object(optics, "background", wall),
          patch.object(optics, "Stream", Record)):
        row = render.panel.fresh(seed, "hidden", model)
    assert row["digests"][0] == old["digests"][0]
    assert row["digests"][1] != old["digests"][1]
    at = render.prior.replay(row["frames"], log[0]["events"], False)["at"]
    case = render.save(cache, row, at, images, empty[0])
    if at is not None:
        assert case["empty"] == old["empty"]
    return dict(score.evaluate(case, cache), previous=old["at"])


def main():
    cv2.setNumThreads(1)
    start = process_time()
    src = ROOT/"results.json"
    baseline = json.loads(src.read_text())
    for p, h in baseline["pins"].items():
        assert score.digest(Path(p)) == h, p
    residual = render.panel.sim.play.desk.residual
    model = residual.fit(residual.pairs()[:4], False)
    cost = json.loads(render.panel.host.CAL.read_text())["cutoff_ms"]
    with TemporaryDirectory() as tmp:
        cases = [repeat(Path(tmp), r, model, cost) for panel in baseline["panels"].values()
                 for r in panel if r["kind"] == "hidden" and r["at"] is not None]
    assert [r["seed"] for r in cases] == [142304, 142305, 142803, 142804]
    files = [Path(__file__), src, ROOT/"PARTIAL.md"]
    pins = {str(p.resolve().relative_to(Path.cwd())): score.digest(p) for p in files}
    result = dict(rows=cases, pins=pins, cpu=process_time()-start)
    (ROOT/"partial.json").write_text(json.dumps(result, allow_nan=False, sort_keys=True)+"\n")
    print([(r["seed"], r["at"], r["keep"]) for r in cases], result["cpu"])


if __name__ == "__main__":
    main()
