import ast
from pathlib import Path
import gzip
import json
import numpy as np
import pytest

from scripts.continual import rival_rgb as image, rival_rgb_score as score


def test_silhouette():
    a = np.full((480,640,3),180,dtype=np.uint8)
    assert image.inclination(a) is None
    for j in range(40):
        k = 100+round(.20*j)
        a[k:k+5,250+j] = [40,43,48]
    x = image.inclination(a)
    assert x[0]==269.5 and abs(x[2]-.2)<.01
    with pytest.raises(ValueError):
        image.inclination(np.zeros((32,32,3)))


def test_public_readout():
    for m in (image,score.approach):
        tree = ast.parse(Path(m.__file__).read_text())
        assert {alias.name for n in ast.walk(tree) if isinstance(n,ast.Import) for alias in n.names}<={
            "cv2","numpy"}
        assert not any(isinstance(n,ast.ImportFrom) for n in ast.walk(tree))


def test_delay_and_causal():
    for g in score.read(909)["games"]:
        for r in g["rows"]:
            last = score.VIEW+1
            px = r["blade"][:last]
            x = score.approach.basis(r["ball"][:last],px)
            px[-2:] = [[1.e6]*7,[2.e6]*7]
            y = score.approach.basis(r["ball"][:last],px)
            np.testing.assert_array_equal(x,y)


def test_wrong_history_and_transfer():
    data = json.loads(gzip.decompress((score.ROOT/"results.json.gz").read_bytes()))
    source = score.read(909)
    for panel,name in ((909,"practice"),(914,"transfer")):
        target = source if panel==909 else score.read(panel)
        reference = data["rows"][name]
        for kind in ("ball","rgb","wrong"):
            answer = score.report(source,target,score.VIEW,kind)
            if kind!="rgb":
                answer.pop("predictions")
            assert answer==reference[kind+"_4"]
    assert reference["rgb_4"]["side"]==104 and reference["ball_4"]["side"]==68
