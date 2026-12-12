"""Audit direct action equivalence, model versus live scoring and signed replay."""
from pathlib import Path
from time import process_time
import numpy as np
from . import tt648_native_finish as T, tt612_report as verify
from .tt4_transfer_trial import _read, _write, _hash

D = T.D


def report():
    p = T.check()
    expert = D.Basis().expert
    limits = D.prior.limits()
    rows = []
    with D.E.grade_environment() as grader:
        start = process_time()
        for c in p["cases"]:
            f = T.ROOT/f'{c["id"]}-prior.json.gz'
            r = _read(f)
            assert r["protocol"]==_hash(T.PLAN) and r["target"]==T.A.receipts.pair_result(r,c["leg"])
            z = dict(id=c["id"],prior=r["target"],sha256=_hash(f),cpu=r["cpu"])
            for role in ("stock","overlap"):
                src = _read(T.history.ROOT/f'{c["id"]}-{role}.json.gz')
                assert src["cut"]==r["cut"] and src["target"]["incoming"]==c["arrival"]
                z[role] = src["target"]
            assert r["actual_suffix"][:10]==_read(T.history.ROOT/f'{c["id"]}-stock.json.gz')["actual_suffix"][:10]
            assert r["targets"] is not None
            k,q,ref = D.packet(r)
            y = expert.predict(k).reshape(10,5)
            np.testing.assert_allclose(r["targets"],q[:5]+y,atol=1.e-12,rtol=0.)
            path = D.achievable(y,q,ref,limits)
            exit_tick = next((i for i,v in enumerate(r["public_suffix"]) if v["x"] and v["x"][4]>.85),20)
            for i,v in enumerate(r["public_suffix"]):
                if 10<=i<min(20,exit_tick):
                    moved = np.array(v["ref"])+limits[0]*r["actual_suffix"][i]
                    np.testing.assert_allclose(moved,path[i-10],atol=1.e-12,rtol=0.)
                else:
                    assert v["change"]==0.
            D.T.fast.load_state(grader,r["history"],D.T.WINDOW)
            loss,ok,_,_,_ = grader.trial([path],long=True)
            rows.append(dict(z,estimated=bool(ok[0]),loss=float(loss[0])))
        estimate_cpu = process_time()-start
    stats = {r:dict(legal=sum(v[r]["legal"] for v in rows),answered=sum(v[r]["powered"] for v in rows),
                saved=[v["id"] for v in rows if v[r]["legal"] and not v["stock"]["legal"]],
                lost=[v["id"] for v in rows if not v[r]["legal"] and v["stock"]["legal"]],
                next_legal=sum(v[r]["next_legal"] is True for v in rows),
                offered=sum(v[r]["next_legal"] is not None for v in rows)) for r in ("stock","overlap","prior")}
    wrong = [v["id"] for v in rows if v["estimated"]!=v["prior"]["legal"]]
    a,b,c = [stats[k] for k in ("prior","overlap","stock")]
    improved = a["legal"]>=21 and a["legal"]>b["legal"] and len(a["lost"])<=1 and a["next_legal"]>=c["next_legal"]
    caught = sum(not v["estimated"] and not v["prior"]["legal"] for v in rows)
    model_ok = len(wrong)<=2 and 3*caught>=2*(len(rows)-a["legal"])
    print(stats,wrong,improved,caught,model_ok,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),stats=stats,rows=rows,
          wrong=wrong,caught=caught,improved=improved,model_ok=model_ok,estimate_cpu=estimate_cpu,cpu=sum(v["cpu"] for v in rows)))
    return stats


if __name__=="__main__":
    verify.signed_changed(T,report(),("prior",))
