from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import exposure_cache as cache

optics = cache.optics
ROOT = Path("artifacts/cl853_exposure_cache")


def fixture(wrist=False, seed=7001):
    cv2 = pytest.importorskip("cv2")
    cv2.setNumThreads(1)
    stream = optics.Stream(optics.Rig(), optics.Sensor(), wrist, seed)
    frame = optics.Frame(np.array([0., 0., .16]), np.zeros(3), np.eye(3))
    return stream, frame


@pytest.mark.parametrize("wrist", (False, True))
def test_identical_images_require_every_exposure_sample(wrist):
    stream, frame = fixture(wrist)
    stamp = .20
    times = list(stream.sensor.exposure(stamp))
    expected = stream.image(stamp, lambda t: frame)
    changed = replace(frame, ball=np.array([0., .08, .16]))
    def late(t):
        return changed if t == times[-1] else frame
    other = stream.image(stamp, late)
    assert not np.array_equal(other, expected)
    with cache.shared() as stats:
        first = stream.image(stamp, lambda t: frame)
        np.testing.assert_array_equal(first, expected)
        first[:] = 0
        reads = []
        def sample(t):
            reads.append(t)
            return frame
        second = stream.image(stamp, sample)
        assert reads == times
        np.testing.assert_array_equal(second, expected)
        second[:] = 0
        np.testing.assert_array_equal(stream.image(stamp, sample), expected)
        np.testing.assert_array_equal(stream.image(stamp, late), other)
        # Even a physical change far below pixel resolution is a miss.
        tiny = replace(frame, flex=np.nextafter(0., 1.))
        stream.image(stamp, lambda t: tiny if t == times[-1] else frame)
        assert (stats.hits, stats.rendered) == (2, 3)


def test_camera_pixels_intrinsics_lens_and_clock():
    stream, frame = fixture()
    def render():
        return stream.image(.1, lambda t: frame)
    with cache.shared() as stats:
        original = render()
        stream.background[0, 0, 0] ^= 1
        render()
        stream.background[0, 0, 0] ^= 1
        stream.noise[0, 0] += 1
        render()
        stream.noise[0, 0] -= 1
        stream.index += 1
        render()
        stream.index -= 1
        stream.sensor = replace(stream.sensor, age=.045)
        render()
        stream.sensor = optics.Sensor()
        lens = stream.rig.table()
        with patch.object(optics.Rig, "table", lambda self: replace(lens, focal=lens.focal+20)):
            render()
        np.testing.assert_array_equal(render(), original)
        assert (stats.hits, stats.rendered) == (1, 6)


def test_budget_and_scope_restore():
    stream, frame = fixture()
    initial = optics.Stream.image
    with pytest.raises(RuntimeError, match="restore"):
        with cache.shared(max_images=1) as stats:
            stream.image(.1, lambda t: frame)
            stream.index += 1
            stream.image(.2, lambda t: frame)
            stream.index -= 1
            stream.image(.1, lambda t: frame)
            assert (stats.stored, stats.hits, stats.rendered) == (1, 1, 2)
            raise RuntimeError("restore")
    assert optics.Stream.image is initial
    with cache.shared(max_bytes=128) as stats:
        for _ in range(2):
            stream.image(.1, lambda t: frame)
        assert stats.stored == stats.payload_bytes == 0 and stats.rendered == 2


def test_same_and_diverging_full_records():
    result = json.loads((ROOT / "results.json").read_text())
    for name, digest in result["hashes"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest
    paths = [Path(p) for p in result["hashes"] if p.endswith("part-0.json.gz")]
    records = {r["role"]: r for path in paths for r in json.loads(gzip.decompress(path.read_bytes()))
               if r["seed"] == result["seed"]}
    assert len(records) == 8
    commands = {tuple(tuple(t["issued"]) for t in r["trace"][:75]) for r in records.values()}
    assert len(commands) > 1
    stats = result["measurements"]["shared"]["stats"]
    assert stats["stored"] <= 160 and stats["payload_bytes"] <= 96 << 20
    for trial in result["measurements"].values():
        assert len(trial["records"]) == len(records)+1
        for entry in trial["records"]:
            data = json.dumps(records[entry["role"]], sort_keys=True, separators=(",", ":")).encode()
            assert sha256(data).hexdigest() == entry["sha256"]
