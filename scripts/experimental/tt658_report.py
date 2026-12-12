"""Verify optical drive queries and compare native short outcomes."""
from pathlib import Path
import numpy as np
from . import tt658_visual_servo as T
from .tt4_transfer_trial import _read, _write, _hash


def verify(bank,role,r):
    count = 0
    for v in r["trace"]:
        i,at = v["i"],v["start"]
        x = r["observed"][at]
        assert at in T.CLOCKS and 0<=i-at<10 and i<20 and x[4]<-.85
        assert not (role=="early" and i>=10 or role=="late" and i<10)
        k = (np.array(x)-[0.,-1.,.95,0.,-3.7,0.])/[.16,.31,.12,.88,.7,1.35]
        rate,drive = bank.heads[at].predict(k).reshape(2,10,5)
        y = rate[i-at] if role=="rate" else drive[i-at]-bank.gain@v["state"]
        np.testing.assert_allclose(np.r_[np.clip(y,-.8,.8),0.],r["commands"][i],rtol=0.,atol=1.e-11)
        count += 1
    return count


def report():
    p = T.check()
    cases = _read(T.C.PLAN)["cases"]
    bank = T.Bank()
    rows = []
    for i in p["selected"]:
        f = T.ROOT/f"case-{i:02}.json.gz"
        z = _read(f)
        c = cases[i]
        assert z["protocol"]==_hash(T.PLAN) and z["parent"]==c["parent"] and z["arrival"]==c["arrival"]
        old = _read(T.B.T.source(i))["results"]["stock"]
        assert c["paid"]==old["base"]["legal"]
        v = dict(i=i,parent=c["parent"],checksum=_hash(f),cpu=z["cpu"],stock=bool(c["paid"]),
                 overlap=bool(old["overlap"]["legal"]),controls=0)
        for role in T.ROLES:
            r = z["out"][role]
            v["controls"] += verify(bank,role,r)
            v[role] = bool(r["legal"])
        rows.append(v)
    assert len({v["parent"] for v in rows})==24
    stats = {role:dict(legal=sum(v[role] for v in rows),saved=sum(v[role] and not v["stock"] for v in rows),
                       lost=sum(v["stock"] and not v[role] for v in rows))
             for role in ("stock","overlap",*T.ROLES)}
    x = stats["full"]
    advance = x["saved"]>=8 and x["lost"]<=1 and all(x["legal"]>v["legal"] for k,v in stats.items() if k!="full")
    out = dict(stats=stats,advance=advance,cpu=sum(v["cpu"] for v in rows),controls=sum(v["controls"] for v in rows))
    print(out)
    _write(T.ROOT/"summary.json",dict(out,rows=rows,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                     fit=_hash(T.ROOT/"fit.json")))


if __name__=="__main__":
    report()
