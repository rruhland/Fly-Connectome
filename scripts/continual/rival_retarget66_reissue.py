"""Verify the integrated live adapter with public CL2063 histories and paired motor telemetry."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import rival_retarget66_audit as audit
from .rival_retarget66_audit import ROOT, live, checked, study
from .rival_clock38_history import save

OUTPUT = ROOT/"reissue.json"


def verify(player, role, rows, original, images, i):
    count = changed = offers = ordinary = 0
    player.begin((-1,1)[i%2])
    a = player.ordinary
    limits = a.player.bank.limits[:,:5]
    for p in original["points"]:
        player.point()
        window = None
        j = -1
        for obs, old in zip(p["obs"], p["actions"], strict=True):
            receipt, x, q, ref = obs
            q, ref = np.array(q), np.array(ref)
            if window is not None:
                _, _, previous, k, result = window
                q[:5], ref[:5] = result["q"][k], previous
            before = len(a.requests)
            u = player.step(receipt, x, q, ref, images.pop(a.phase,None))
            count += 1
            if len(a.requests) != before:
                j += 1
                idx = (i, p["point_index"], j)
                expected = rows.pop(idx, None)
                assert bool(player.retargeting) == (expected is not None), (idx,a.phase,player.branch)
                if expected is not None:
                    offers += 1
                    if role!="frozen":
                        outcome = expected["results"][role]
                        grade = outcome["grades"][0]
                        n = min(expected["horizon"], len(outcome["q"]))
                        if grade["hit"]:
                            n = min(n,(round(grade["approach"][0]*480)+7)//8)
                        window = (idx, n, ref[:5], 0, outcome)
                        assert a.retarget.map.n == expected["before"][role]
            if window is not None:
                idx, n, current, k, result = window
                np.testing.assert_allclose(u, result["tape"][k], rtol=0.,atol=1.e-8,err_msg=str(idx))
                changed += int(np.max(np.abs(np.subtract(u, old[:5]))) > 1.e-8)
                ordinary += 1
                following = np.clip(current+limits[0]*u, limits[1], limits[2])
                window = (idx,n,following,k+1,result) if k+1 < n else None
        assert window is None
    assert not images and player.samples == original["samples"]
    if role!="frozen":
        assert a.requests == original["requests"]
    return [count, offers, ordinary, changed]


def run():
    sys.setrecursionlimit(8500)
    from . import rival_stride63 as stride, rival_clock38_trial as library
    from . import intercept_games as original, rival_rise68 as high
    files = {Path(__file__), *(Path(m.__file__) for m in
             (stride, library, stride.live, stride.opening, stride.job, original, high))}
    evidence = checked(audit.path("stride"), files)
    prior, _ = stride.sample.trained(files)
    ingredients = library.load(files)
    direction = stride.opening.load(files)
    report = {}
    with original.context(), stride.job.guard.supported():
        for role,with_high in (("cold",False),("cold",True),("raw",True),("frozen",True)):
            frozen = role=="frozen"
            a = stride.job.player("frozen" if frozen else "original",[])
            a.flight = stride.live.Track(prior,not frozen)
            a.retarget = live.Memory(role=="cold")
            controller = live.extend(high.extend(stride.Controller) if with_high else stride.Controller)
            rows = {tuple(r["index"]):r for r in evidence["rows"]}
            def state():
                return dict(stride.job.state(a),transit=a.flight.signature())
            first = state()
            counts = []
            for i, g in enumerate(study.games(audit.STRIDE, "carry", files)):
                agent = controller(a, *ingredients, opening=direction)
                result = verify(agent, role, rows, g, dict(g["samples"]), i)
                counts.append(result)
                if frozen:
                    assert state() == first and a.retarget.map.n == 0
                else:
                    saved = stride.job.read(audit.STRIDE/f"carry-{i}.json.gz")
                    assert state() == saved["after"]
            assert not rows
            if role!="frozen":
                assert a.retarget.map.n == evidence["lessons"][role]
            label = role+("_high" if with_high else "")
            report[label] = dict(total=np.sum(counts,axis=0).tolist(), by_game=counts,
                                 signature=a.retarget.signature())
            print(label,report[label]["total"],report[label]["signature"],round(process_time(),1),flush=True)
    save(OUTPUT, dict(report=report,cpu=process_time(),pins=study.pins(files)))


if __name__=="__main__":
    run()
