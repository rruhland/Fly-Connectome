import json
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts import so101_local
from scripts.continual import real_bouncing


def packet(folder, held):
    folder.mkdir(parents=True)
    cameras = []
    for i, label in enumerate(("Arm View", "Tabletop View")):
        cameras.append(dict(label=label, captured_at_ms=100 + i * 8, camera_id=str(i)))
        im = Image.new("RGB", (640, 480))
        if held:
            x = 200 + i * 100
            ImageDraw.Draw(im).ellipse((x - 18, 222, x + 18, 258), fill="white")
        im.save(folder / f"camera-{i}.jpg")
    (folder / "observation.json").write_text(json.dumps(dict(cameras=cameras)))


def test_pair_uses_label_order_and_preserves_timestamp_difference(tmp_path):
    folder = tmp_path / "sample"
    packet(folder, True)
    pair, delta = so101_local.camera_pair(folder, "Tabletop View", "Arm View")
    assert pair.shape == (2, 480, 640, 3) and pair.dtype == np.uint8
    assert delta == -8
    assert pair[0, 240, 300, 0] > 240 and pair[1, 240, 300, 0] < 10
    with pytest.raises(ValueError, match="distinct camera"):
        so101_local.camera_pair(folder, "Arm View", "Arm View")
    with pytest.raises(ValueError, match="distinct camera"):
        so101_local.camera_pair(folder, "missing", "Arm View")


@pytest.mark.skipif(sys.platform != "linux", reason="The original white-ball detector builds a Linux .so")
def test_static_visibility_with_native_detector(tmp_path):
    packet(tmp_path / "held" / "sample1", True)
    packet(tmp_path / "empty" / "sample2", False)
    report = so101_local.views(tmp_path, "Tabletop View", "Arm View")
    assert report["clean"]
    assert report["samples"]["empty"] == [dict(folder="sample2", wrist_minus_external_ms=-8)]


def test_archived_table_to_drop_commands():
    report = real_bouncing.replay()
    assert report["table_strokes"] == 22
    drops = report["drops"]
    assert drops["online"]["flights"] == [8, 9, 8, 13]
    assert drops["online"]["motor_updates"] > 0
    assert drops["frozen"]["motor_updates"] == 0
    assert drops["cold"]["motor_updates"] > 0
    assert sum(r["verified_ticks"] for r in drops.values()) == 2543
