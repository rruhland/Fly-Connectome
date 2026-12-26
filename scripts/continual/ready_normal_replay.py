"""CL1488. Reissue the six stored action channels from launch in a rebuilt court."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from resource import getrusage, RUSAGE_CHILDREN
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl1488_ready_normal")
DECK = Path("artifacts/tt2427_cl909_roster/allocation.json")
PITCH = (-1.5, 4.25, 2.25, -3.75)


def cpu():
    child = getrusage(RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def geometry(arena, angle, settings):
    """Verify the rebuilt local top normal directly from the compiled quaternion."""
    blade = arena.model.geom("learner_racket")
    w,x,y,z = blade.quat
    normal = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    t = np.deg2rad(angle)
    goal = np.array([np.cos(t)/np.sqrt(2)]*2+[np.sin(t)])
    np.testing.assert_allclose(normal, goal, rtol=0, atol=2.e-7)
    np.testing.assert_allclose(normal, settings["normal"], rtol=0, atol=1.e-14)
    np.testing.assert_allclose(blade.pos, [0.,0.,-.092], atol=1.e-14, rtol=0)
    p = arena.model.body("learner_paddle")
    np.testing.assert_array_equal(p.inertia, settings["inertia"])
    np.testing.assert_array_equal(p.iquat, settings["inertia_quat"])
    return normal.tolist()


def replay(a, resources, roi, w, card, shot, row, cuts, i):
    camera, rig = resources[:2]
    a.launch(shot, card=card)
    a.partner.reset(seed=card["seed"])
    eye = roi.observer(rig,a.control_dt,False,camera)
    tape = np.asarray(row["actions"])
    assert tape.shape == (len(row["obs"]),6) and abs(tape).max() <= .8 and not tape[:,5].any()
    assert card["id"] == row["id"] and cuts["index"][i] == i
    observed = []
    receipt, ctrl_error, checked = False, 0., False
    for j,(u,(reward,x,q,ref)) in enumerate(zip(tape,row["obs"],strict=True)):
        angles = a.joints.copy()
        ctrl = a.data.ctrl[a._arm_ids[1][2]]
        assert reward == receipt
        np.testing.assert_array_equal(angles[:5], q)
        ctrl_error = max(ctrl_error,float(abs(ctrl[:5]-ref).max()))
        if j == row["req"]["tick"]:
            np.testing.assert_array_equal(angles, cuts["q"][i])
            np.testing.assert_array_equal(ctrl, cuts["ref"][i])
            np.testing.assert_array_equal(before, cuts["prev"][i])
            checked = True
        before = angles.copy()
        mark = eye.step(j,camera,angles)[1]
        restored = None if mark is None else mark.tolist()
        assert restored == x, (card["id"], j, restored, x)
        observed.append(restored)
        n = len(a.events)
        _,_,done,limit,_ = a.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not limit and (not done or j==len(tape)-1)
        receipt = any(e["kind"]=="legal_return" and e["side"]==1 for e in a.events[n:])
    assert checked and ctrl_error < 1.e-10
    events = list(a.events)
    assert w.digest_json(events)==w.digest_json(row["events"])
    grade = w.W.native_stats(events,truncated=True)
    contacts = [e for e in events if e["kind"]=="contact" and e["side"]==1]
    assert bool(contacts)==row["hit"] and grade["legal_serve"] and grade["opening_delivered"]
    assert grade["near"]==int(bool(row["side"]))
    side = 0
    if grade["near"]:
        paid = [e for e in events if e["kind"]=="legal_return" and e["side"]==1][-1]
        side = 1 if paid["location"][0]>=0 else -1
        assert paid["step"] == len(tape)
    assert side==row["side"]
    return dict(id=row["id"],steps=len(tape),marks=sum(x is not None for x in observed),
                error=ctrl_error,contacts=len(contacts),paid=grade["near"],side=side,
                events=len(events),actions_sha256=w.digest_json(row["actions"]),
                events_sha256=w.digest_json(events),observations_sha256=w.digest_json(observed))


def run():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import tool_frame_capture as rig
    files = {Path(__file__), DECK, ROOT/"PROTOCOL.md", ROOT/"results.json"}
    stand = rig.capture.actor.game.game.cap.opening.live.base.stand
    world = env.S.M.T.b
    files.update(Path(m.__file__) for m in (stand, rig, world, w, w.W, w.N, far, roi, roi.ROI,
                                               env, env.S.C.speed))
    deck = json.loads(DECK.read_text())["deck"]
    summary = json.loads((ROOT/"results.json").read_text())
    groups = []
    with env.S.C.speed.fast_court():
        for slot, angle in enumerate(PITCH):
            assert summary["groups"][slot]["target"]==angle
            archive = ROOT/f"live-{slot}.json.gz"
            cut = ROOT/f"cuts-{slot}.npz"
            files.update([cut,archive])
            d = json.loads(gzip.decompress(archive.read_bytes()))
            assert all(digest(k)==v for k,v in d["pins"].items())
            assert len(d["rows"])==4
            with (stand.arena_context(), rig.fixture((0.,np.deg2rad(angle))), world.world() as (a, resources),
                  patch.object(w.N,"S",far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]), np.load(cut) as cuts):
                a.max_steps = 1000000
                normal = geometry(a,angle,d["settings"])
                entries = []
                for i,r in enumerate(d["rows"]):
                    card = deck["assessment"][4*slot+i]
                    shot = deck["shots"][str(card["id"])]
                    proof = replay(a,resources,roi,w,card,shot,r,cuts,i)
                    report = summary["groups"][slot]["rows"][i]
                    assert proof["id"]==report["id"] and proof["paid"]==report["paid"]
                    entries.append(proof)
                    print(slot, i, proof["id"], proof["paid"], round(cpu(),2), flush=True)
                groups.append(dict(pitch=angle, normal=normal, rows=entries))
    rows = [r for g in groups for r in g["rows"]]
    assert len({r["id"] for r in rows})==16
    result = dict(groups=groups, totals={k:sum(r[k] for r in rows) for k in
                  ("steps","marks","contacts","paid","events")}, max_error=max(r["error"] for r in rows),
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(files)},cpu=cpu())
    path = ROOT/"replay.json"
    if path.exists():
        assert result==dict(json.loads(path.read_text()),cpu=result["cpu"])
    else:
        with path.open("x") as f:
            json.dump(result,f,allow_nan=False)
            f.write("\n")
    print(result["totals"],cpu())


if __name__ == "__main__":
    run()
