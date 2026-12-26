"""CL1525. Reconstruct CL1516 from public tapes, then compare public readings."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace

import numpy as np

from . import filtered_drive as model
from .filtered_drive import ROOT, old


def grade(saved):
    def measured(role):
        p = saved[role]["public"]
        return [p["drive"], np.rad2deg(np.arcsin(p["normal"][2])), p["proxy"][1]]
    return np.subtract(measured("drive"), measured("base"))


def assess(m, game, saved, player, filters, keys, banks):
    request = game["requests"][0]
    point, = game["points"]
    assert point["card"]["id"] == saved["id"] and not request["revision"]["changed"]
    tick = request["tick"]
    f = np.array(request["choice"]["f"])
    fraction = request["revision"]["selected"]
    ids, w = m.decoder.address(keys, f)
    first, second = (w@bank[ids] for bank in banks)
    code = first if fraction == 0. else second if fraction == 1. else (1.-fraction)*first+fraction*second
    history = np.array([o[3] for o in point["obs"][tick+1-filters.shape[1]:tick+1]])
    q = np.array(point["obs"][tick][2])
    player.origin = history[-1]
    _, base, fallback = m.widened(code, f[2]*60., player.origin, player.bank.limits)
    edit, meta = old.correct(base, code, f, player, filters)
    assert saved["edits"] == [meta]
    at = meta["at"]
    recovery = request["recovery"]-tick
    assert recovery >= at+1.
    np.testing.assert_array_equal(base[:recovery], np.array(point["actions"])[tick:tick+recovery, :5])
    assert saved["first"] == int(np.flatnonzero(np.any(base != edit, axis=1))[0])

    def joints(rate):
        return model.response(q, history, player.bank.limits, filters, rate)

    def predict(rate):
        return model.window(player.pose, player.shift, f, at, joints(rate))

    original = predict(base)
    effect = predict(edit)-original
    fields = model.basis(filters, at, len(base))
    jac = model.linear(predict, base, fields)
    pulse_null, pulse = model.protect(jac[:, :, :5])
    protected, expanded = model.protect(jac)
    # Extra controls after the primary audit. The proposed rates never change.
    actual = np.array([o[2] for o in point["obs"][tick:tick+len(base)+1]])
    check = model.window(player.pose, player.shift, f, at, actual)
    stride = player.bank.limits[0]
    planned = joints(base)
    ref = model.references(player.origin, base, player.bank.limits)
    np.testing.assert_array_equal(ref[:recovery+1], np.array(
        [o[3] for o in point["obs"][tick:tick+recovery+1]]))
    diagnostics = dict(
        pulse_window=np.linalg.svd(jac[:, :2, :5]@pulse_null, compute_uv=False).tolist(),
        expanded_window=np.linalg.svd(jac[:, :2]@protected, compute_uv=False).tolist())

    def limits(name, sign, rates):
        # Difference between the desired and realized *changes* in target.
        realized = model.references(player.origin, rates, player.bank.limits)
        requested = (rates-base)*stride
        loss = np.diff(realized-ref, axis=0)-requested
        before = int(np.ceil(at+1))
        axes = np.flatnonzero(np.max(abs(loss[:before]), axis=0) > 1e-10)
        # Algebra only, never a valid command sequence for play.
        impulses = np.array([np.convolve(u, h)[:len(u)] for u, h in zip(requested.T, filters)]).T
        free = planned+np.vstack((np.zeros(5), np.cumsum(impulses, axis=0)))
        shadow = model.window(player.pose, player.shift, f, at, free)-original
        anchor = model.window(player.pose, player.shift, f, at, actual+joints(rates)-planned)-check
        diagnostics[name+str(sign)] = dict(axes=axes.tolist(), loss=np.sum(abs(loss[:before]), axis=0).tolist(),
            free=shadow.tolist(), passes=model.passes(shadow, "speed" if name=="old" else name, sign),
            anchored=anchor.tolist())

    limits("old", 1, edit)
    projections = {}
    if expanded["rank"] == 2:
        projections = model.projected(predict, base, fields, jac, protected, limits)

    return dict(id=saved["id"], game=saved["game"], at=at, recovery=recovery, fallback=fallback,
                base=original.tolist(), effect=effect.tolist(), public=grade(saved).tolist(),
                base_error=(original-check).tolist(), pulse=pulse, expanded=expanded,
                diagnostics=diagnostics, projection=projections, old_pass=model.passes(effect, "speed", 1))


def main(pilot=False):
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import approach_width as m, queued_motion
    root = ROOT.parent
    saved = old.ROOT/"results.json"
    history = root/"cl1507_response_transfer/carry/live-0.json.gz"
    archives = [root/f"cl908_intercept_memory/train-{i}.npz" for i in range(4)]
    alternative = root/"cl1493_interactive_credit/alternative.npz"
    shift = root/"cl159_signed_gap/observations.npz"
    limits = root/"cl242_recall_games/motor.npz"
    files = {Path(__file__), ROOT/"PROTOCOL.md", saved, history, shift, limits, alternative,
             body.MODEL, *archives, *(Path(x.__file__) for x in (model, m, m.decoder, old, queued_motion, body))}
    prior = json.loads(saved.read_text())
    data = json.loads(gzip.decompress(history.read_bytes()))
    for source in (prior, data):
        for file, digest in source["pins"].items():
            assert sha256(Path(file).read_bytes()).hexdigest() == digest
    nominal = [r for r in prior["rows"] if r["height"] == 0.]
    assert [r["game"] for r in nominal] == list(range(12))
    keys = np.vstack([np.load(p)["keys"] for p in archives])
    banks = (np.vstack([np.load(p)["coordinates"] for p in archives]), np.load(alternative)["coordinates"])
    player = SimpleNamespace(pose=body.Arm(), shift=np.load(shift)["shift"],
                             bank=SimpleNamespace(limits=np.load(limits)["limits"][:, :5]))
    rows = []
    for game, record in zip(data["games"], nominal, strict=True):
        row = assess(m, game, record, player, np.array(prior["filters"]), keys, banks)
        rows.append(row)
        if pilot:
            print(row["id"], row["pulse"], row["expanded"], row["effect"][2])
            return
    assert "mujoco" not in sys.modules
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    with (ROOT/"results.json").open("x") as out:
        json.dump(dict(rows=rows, pins=pins, cpu=process_time()), out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:] == ["--pilot"])
