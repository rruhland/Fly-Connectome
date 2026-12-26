"""CL1482. Counterfactual 30 Hz terminal return, limited to archived cues."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import gzip
import json
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl1482_tail_recovery")
SOURCES = [Path("artifacts/cl909_intercept_games/carry/live-3.json.gz"),
           Path("artifacts/cl914_stroke_replication/carry/live-0.json.gz")]
COUNT = 2*np.pi/4096
ROLES = ("simple", "feedback")


def terminal(k, home, ref, q, before, stride, measured):
    """Only the last 34 pitch counts change, with the usual position stops."""
    e = (home-ref)/COUNT
    coarse = np.sign(e)*np.minimum(.8*stride/COUNT, np.maximum(abs(e)-34, 0.))
    delta = np.zeros(3)
    if k % 2 == 0:
        proposed = .5*e
        if measured:
            read = np.rint(q/COUNT)
            proposed += .15*(ref/COUNT-read)-.3*(read-np.rint(before/COUNT))
        delta = np.clip(np.rint(proposed), -8., 8.)
        delta = np.where((abs(e) <= 1.) & (abs(proposed) < 1.), e, delta)
        # Avoid clamping beyond the table's hard stops at home.
        delta = np.clip(delta, e-34., e+34.)
    return np.clip(np.where(abs(e) > 34.+1.e-8, coarse, delta)*COUNT/stride, -.8, .8)


def metadata(g):
    p, = g["points"]
    rec = g["requests"][0]["recovery"]
    cue = g["requests"][1]["tick"]
    assert g["returns"] >= 1 and rec < cue
    return p, rec, cue, g["returns"] >= 2


def pair(a, witness, g, role):
    p, rec, cue, won = metadata(g)
    tape = np.array(p["actions"])
    obs = np.array([o[2:] for o in p["obs"]])
    idx = a._arm_ids[1][2][:5]
    stride = 8*a._joint_increments[idx]
    home = obs[0, 1]
    a.launch(p["shot"], card=p["card"])
    a.partner.reset(seed=p["card"]["seed"])
    samples = []
    end = min(cue+90, len(tape)-1) if won else cue
    fault = False
    for j in range(end+1):
        q, u = a.joints[:5].copy(), a.data.ctrl[idx].copy()
        if j <= cue:
            samples.append([q, u])
        if j == end:
            break
        action = tape[j].copy()
        if role != "archive" and rec <= j < cue:
            action[1:4] = terminal(j-rec, home[1:4], u[1:4], q[1:4], samples[j-2][0][1:4],
                                    stride[1:4], role=="feedback")
        _, _, done, cap, _ = a.exchange(action, witness.motor.MP.FAR_COMMAND)
        assert not cap
        if done:
            fault = True
            break
        if j >= cue and len([e for e in a.events if e["kind"]=="legal_return" and e["side"]==1]) >= 3:
            break
    data = np.array(samples)
    n = cue+1 if role == "archive" else rec+1
    diff = float(abs(data[:n]-obs[:n]).max())
    assert diff < 1.e-8, (role, diff)
    assert len(samples) == cue+1, ("early interruption", role, j)
    paid = [e["step"] for e in a.events if e["kind"]=="legal_return" and e["side"]==1]
    expected = [e["step"] for e in p["events"] if e["kind"]=="legal_return" and e["side"]==1]
    assert paid[:2] == expected[:2]
    if role == "archive" and won:
        assert paid[:3] == expected[:3], (paid, expected)
    return dict(trace=data[rec-2:cue+1].tolist(), prefix_error=diff, fault=fault,
                paid=bool(len(paid)>=3) if won else None, paid_ticks=paid)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run():
    sys.setrecursionlimit(6000)
    start = process_time()
    from . import offer_capture as cap
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    plan = w.G.S.C.NEAR.source.PLAN
    stand = cap.game.cap.opening.live.base.stand
    files = {ROOT/"PROTOCOL.md", Path(__file__), plan, *SOURCES}
    files.update(Path(m.__file__) for m in [w, w.G.S.C.speed, w.W, w.N, far, cap, cap.game,
                                            stand, cap.game.cap.opening])
    streams = [json.loads(gzip.decompress(p.read_bytes()))["games"] for p in SOURCES]
    rows = []
    with (stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(cap._read(plan)["ready"]) as (a,_), patch.object(w.N,"S",far), w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        cap.game.cap.opening.geometry(a.model,"stock")
        a.max_steps = 1000000
        files.update(Path(sys.modules[cls.__module__].__file__) for cls in type(a).__mro__ if
                     hasattr(sys.modules[cls.__module__],"__file__") and
                     Path(sys.modules[cls.__module__].__file__).resolve().is_relative_to(Path.cwd()))
        for i in range(24):
            for panel, games in enumerate(streams):
                if process_time()-start > 120:
                    break
                g = games[i]
                p, rec, cue, won = metadata(g)
                row = dict(game=i, panel=panel, rec=rec, cue=cue, won=won, uid=p["card"]["id"])
                for role in (("archive",)+ROLES if i==0 else ROLES):
                    row[role] = pair(a, w.W, g, role)
                rows.append(row)
                print(i, panel, won, row["feedback"]["paid"], round(process_time()-start, 2), flush=True)
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    out = dict(pins=pins, rows=rows, cpu=process_time()-start)
    with gzip.GzipFile(ROOT/"traces.json.gz", "xb", mtime=0) as f:
        f.write(json.dumps(out, allow_nan=False).encode())


if __name__ == "__main__":
    run()
