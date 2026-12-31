"""CL2070. Privileged offline mechanical search with fixed observed windows."""
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import desk_authority57 as teacher, desk_authority57_score as audit
from .passive_turn70_live import ROOT, LOCK, N, archive, setup

PATH = ROOT/"opportunity.json.gz"


def batch(family):
    rows = []
    refs = teacher.source.CHOICES
    order = [refs[family], *(v for v in refs if v != refs[family])]
    fits = teacher.delivery.read(teacher.delivery.fit.FIT)["kernels"]
    arms = np.array([fits[k] for k in order])
    for i in range(family*4, family*4+4):
        group = archive.load(ROOT/f"room-{i}.json.gz")
        assert group["i"] == i and group["inputs"] == sha256(LOCK.read_bytes()).hexdigest()
        name,_,p,law = setup.body(i)
        assert name == group["response"] == order[0]
        np.testing.assert_array_equal(law, arms[0])
        for j,record in enumerate(group["histories"]["turn"]):
            r = group["rows"][record["row"]]
            heights = r["clearance"]
            tiny = audit.judge.streak(r["hits"][:len(heights)], heights, .025)
            rows.append(dict(r, params=p[j], i=i, j=j, small=tiny))
    return rows, arms, order


def source():
    files = [Path(__file__), ROOT/"OPPORTUNITY.md", LOCK, Path(teacher.__file__),
             Path(audit.__file__), Path(teacher.grade.__file__), Path(audit.judge.__file__)]
    files.extend(ROOT/f"room-{i}.json.gz" for i in range(N))
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def check(family, result):
    rows, arms, order = batch(family)
    assert [j for j,r in enumerate(rows) if r["active"]] == result["active"]
    active = [r for r in rows if r["active"]]
    rates = {}
    for key in ("initial", "final"):
        prior = key == "initial"
        tape = np.asarray([r["command"] for r in active] if prior else result["commands"])
        expected = np.asarray(result[key])
        # The CL2057 summary assumes a nominal-first order, so consume only its
        # ordered independent witness and common minima. Our first fit varies.
        report, common, histories = audit.record(active, tape, arms, expected, prior)
        assert report["valid"] == len(active)
        rates[key] = np.stack([common, np.array([r["powers"] for r in histories[0]])], axis=1)
        assert all(r["contacts"][0][0] == 0. for group in histories for r in group)
    return rates


def compare(base, alt):
    out = {}
    for j, name in enumerate(("common", "acting_fit")):
        a, b = base[:,j,:2], alt[:,j,:2]
        delta = (b[...,None] >= np.array([1,2,3,4,8])).astype(int) - (a[...,None] >= np.array([1,2,3,4,8]))
        out[name] = dict(initial=audit.counts(a), final=audit.counts(b),
                         gain=(delta>0).sum(axis=0).tolist(), loss=(delta<0).sum(axis=0).tolist())
    return out


def verify():
    d = archive.load(PATH)
    assert d["source"] == source()
    rates = [check(i, r) for i,r in enumerate(d["results"])]
    orig, alt = (np.concatenate([r[key] for r in rates]) for key in ("initial", "final"))
    return dict(offered=60, active=len(orig), cpu=d["cpu"], **compare(orig, alt))


def main():
    if PATH.exists():
        print(verify())
        return
    began = process_time()
    source_hash = source()
    panels = [batch(i) for i in range(3)]
    if sum(r["combined"] >= 2 for p,_,_ in panels for r in p) >= 6:
        print("No pair deficit to diagnose")
        return
    results = [teacher.explore(rows, arms, 207070+i) for i,(rows,arms,_) in enumerate(panels)]
    archive.save(PATH, dict(source=source_hash, results=results, cpu=process_time()-began))
    print(verify())


if __name__ == "__main__":
    main()
