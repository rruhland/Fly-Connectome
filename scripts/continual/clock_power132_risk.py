"""Post-run interruption stress. Branch the measured-clock field at every receipt."""
from copy import copy
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np

from . import clock_power132 as clock, clock_power132_panel as panel

PANELS = ("ordinary", "higher", "delayed", "change")
ROLES = ("carry", "trained_middle", "trained_old", "original")
HEADER = ("receipt_s", "step", "measured_step", "tracking_gap", "first", "later", "range", "later_range")
PLAN = panel.ROOT/"HOLDS.md"
OUTPUT = panel.ROOT/"holds.json"
TABLE = panel.ROOT/"receipts.json.gz"


def witness(world, ack, scratch):
    """Fork a self-contained Rig92 value. The source never receives a held sample."""
    clone = copy(world)
    clone.mem = world.mem.copy()
    clone.samples = scratch
    clone.samples[0] = world.samples[world.count]
    clone.count = 0
    _, trace = clone.read(ack+1.)
    idx = trace[:, 0].searchsorted(np.array([ack, ack+.5, ack+1.])+1.e-10, side="right")-1
    assert idx[0] >= 0 and idx[-1] == clone.count
    face = trace[:, clock.C.FACE]
    distance = np.linalg.norm(np.diff(face, axis=0), axis=1).cumsum()
    path = np.diff(np.r_[0., distance][idx])*1000.
    z = [np.ptp(face[a:b+1, 2])*1000. for a, b in zip(idx[:-1], idx[1:], strict=True)]
    return [*path, *z], trace


def receipts(p, cfg, row):
    """For a completed clock.play record, return the HEADER array. Distances in mm."""
    if not row["active"]:
        return np.empty((0, len(HEADER)))
    doc = row["record"]
    w = clock.physics.Field(p, tool=cfg.get("tool", "desk_pitch"), law=cfg.get("law"))
    scratch = np.empty((735, 26))
    history = []
    previous = np.zeros(3)
    for entry in doc["exchanges"]:
        q, _ = w.read(max(0., entry["sampled"]))
        q = np.rint(q)
        assert (np.asarray(p[:5])+np.r_[0., q, 0.]*clock.TICK).tolist() == entry["q"][:5]
        if entry["wrote"] or entry.get("retained"):
            def counts(key):
                return np.array(clock.active.base.counts(entry[key][:5], doc["home"])[1:4])
            u = counts("issued")
            ack = entry["ack"]
            w.receive(ack, u)
            state = [ack, np.linalg.norm(u-counts("ref")), np.linalg.norm(q-previous),
                     np.linalg.norm(u-q)]
            result, last = witness(w, ack, scratch)
            history.append([*state, *result])
        previous = q
    if doc.get("terminal_feedback"):
        w.read(doc["terminal_feedback"]["sampled"])
    assert history
    assert all(row[k] == v for k, v in clock.grade(w, doc, row["until"]).items())
    if w.when < ack+1.:
        w.read(ack+1.)
    anchor = w.samples[:w.count+1, 0].searchsorted(last[0, 0])
    np.testing.assert_array_equal(last, w.samples[anchor:anchor+len(last)])
    return np.array(history)


def report(cases):
    """All active observations, final receipts and maxima over each attempt."""
    all_rows = np.vstack(cases)
    worst = np.stack([a[:, 4:].max(axis=0) for a in cases])
    last = np.array([a[-1, 4:] for a in cases])
    def moments(a):
        return dict(zip(HEADER[4:], np.quantile(a, [.5, .90, 1.], axis=0).T.tolist(), strict=True))
    association = np.corrcoef(all_rows[:, 1:5].T)[3, :3]
    return dict(n=len(cases), receipts=len(all_rows), all=moments(all_rows[:, 4:]),
                worst=moments(worst), last=moments(last),
                pearson=dict(zip(HEADER[1:4], association.tolist(), strict=True)))


def run():
    t = process_time()
    files = {PLAN, Path(__file__)}
    tables, results = {}, {}
    for name in PANELS:
        arrays = {k: [] for k in ROLES}
        records = {}
        for i in range(panel.COUNTS[name]):
            path = panel.path(name, i)
            files.add(path)
            data = json.load(gzip.open(path))
            assert data["pins"] == panel.materials()[-1]
            p, _, cfg = panel.room(name, i)
            for j, trial in enumerate(data["trials"]):
                for key in ROLES:
                    idx = trial["roles"][key]["index"]
                    a = receipts(p[j], cfg[j], trial["paths"][idx])
                    records[f"{i}-{j}-{key}"] = a.tolist()
                    if len(a):
                        arrays[key].append(a)
        tables[name] = records
        results[name] = {k: report(v) for k, v in arrays.items()}
        print(name, round(process_time()-t, 2), [results[name][k]["receipts"] for k in ROLES], flush=True)
    payload = json.dumps(dict(labels=HEADER, cases=tables), allow_nan=False,
                         sort_keys=True, separators=(",", ":")).encode()
    if TABLE.exists():
        assert gzip.decompress(TABLE.read_bytes()) == payload
    else:
        TABLE.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
    content = dict(stats=results, cpu=process_time()-t, pins=panel.source.delivery.pins(files | {TABLE}))
    if OUTPUT.exists():
        old = json.loads(OUTPUT.read_bytes())
        old["cpu"] = content["cpu"]
        assert old == content
    else:
        OUTPUT.write_text(json.dumps(content, sort_keys=True, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    run()
