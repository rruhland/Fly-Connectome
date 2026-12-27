import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import context_reuse as memory

ROOT = Path("artifacts/cl1857_travel_rebound")


def read(p):
    return json.loads(gzip.decompress((ROOT/p).read_bytes()))


def results():
    return read("results.json.gz")


def test_decisions_depend_only_on_prior_result_for_own_preparation():
    decisions = read("decisions.json.gz")["panels"]
    for panel, group in results()["panels"].items():
        for r in group["rows"]:
            i = r["i"]
            if not r["slot"]:
                bank = memory.Memory([])
            if panel=="original":
                path = f"artifacts/cl1813_repeat_land/{i//24}/active-{i%24}.json.gz"
            else:
                path = f"artifacts/cl1820_context_reuse/varied-reset-0/active-{i}.json.gz"
            with gzip.open(path) as f:
                a, = json.load(f)
            args = (a["local_body"], np.array(a["prefix"]["origin"][1:4])/memory.STEP)
            choice = bank.choose(*args, "carry")
            assert choice==(r["chosen"], r["source"])
            if r["chosen"]:
                assert r["source"]<r["slot"]
                a, = read(f"{panel}-{i//24}/active-{i%24}.json.gz")
            lesson = memory.observe(a["detections"])
            assert lesson==decisions[panel][i]["lesson"]==r["carry"]["lesson"]
            bank.add(*args, lesson)


def test_robust_powers_and_marker_completeness():
    d = results()
    n = []
    for p in d["panels"].values():
        for r in p["rows"]:
            for role in ("ordinary", "carry"):
                b = r[role]
                assert b["n"]==b["counts"][6] and b["floor"]==min(b["counts"])
                assert b["high"]==b["strict"][6] and b["strong"]==min(b["strict"])
                assert not any(h>c for h,c in zip(b["strict"], b["counts"], strict=True))
            if r["first"] is not None:
                a, b = r["ordinary"], r["carry"]
                n.append([b[k]-a[k] for k in ("peak","image","n")])
    real, camera, gain = np.array(n).T
    assert len(n)==22 and np.all(real*camera>0)
    assert np.mean(abs(real-camera))==pytest.approx(d["total"]["observed"]["mae"])
    assert sum(gain!=0)==4 and max(real[gain!=0])<0<max(gain)
    assert d["total"]["carry"]["n"]==112 and d["total"]["ordinary"]["n"]==111
    assert d["total"]["carry"]["strong"]<d["total"]["ordinary"]["strong"]


def test_holds_have_no_starts_and_no_powers():
    for i, h in enumerate(results()["holds"]):
        row, = read(f"original-2/select-{24+i}.json.gz")
        assert row["seed"]==h["seed"] and row["level"] is None
        assert not any(t["started"] for t in row["trace"])
        assert not row["contacts"]
