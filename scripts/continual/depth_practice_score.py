"""CL1881. Held movement and bounce tests, separately graded."""
from pathlib import Path
import numpy as np

from . import rim_authority_score as screen, depth_practice_fit as practice
from .depth_practice_fit import setup, skill, pair, ROOT, FIT, films, sessions, probe, ANCHOR

RESULT = ROOT/"results.json.gz"
ROLES = ("base","reach","learned","mirror","ready")


def inputs():
    return [*practice.inputs(),Path(__file__),FIT,screen.RESULT,Path(screen.__file__)]


def variants(e,r,w):
    j = e["switch"]
    sign = 0.
    if j is not None:
        phase,duration,_ = e["cycle"][0]
        v = e["frames"][j]["obs"].get("shaft")
        sign = probe.direction(probe.offset(v,(1.-phase)*duration/30))
    fixed = np.array(r["local_body"])
    return np.concatenate((e["x"][None],skill.command(e,ANCHOR[None],sign),
                           skill.command(e,w[None],sign),skill.command(e,w[None],-sign),
                           skill.command(e,w[None],sign,fixed)))


def main():
    law = pair.read(FIT)
    assert law["pins"]==films.src.pins(practice.inputs())
    w = np.array(law["w"])
    ref = pair.read(screen.RESULT)
    rows = []
    with pair.runtime() as (play,sim):
        for (d,e,r),earlier in zip(setup.batch(),ref["rows"],strict=True):
            assert r["seed"]==earlier["seed"]
            x = variants(e,r,w)
            u,q,slots = screen.evaluate(e,r,x,play,sim)
            np.testing.assert_array_equal(u[0],e["tape"])
            for k,t in zip(ROLES[:2],slots[:2],strict=True):
                assert earlier[k]["first"]==t["first"]
                np.testing.assert_array_equal(earlier[k]["shifts"],t["shifts"])
            test = None
            if e["switch"] is not None:
                test = practice.exercise(e,np.stack([ANCHOR,w]),play)
            rows.append(dict(seed=d["seed"],panel=d["name"],i=d["i"],entry=d["entry"],exercise=test,
                             changes=(u!=u[2]).any(axis=(1,2)),**dict(zip(ROLES,slots,strict=True))))
    groups = {"original":rows[:48],"varied":rows[48:72],"change":rows[72:96],
              "repeat":rows[96:],"subsequent":rows[48:],"all":rows}
    assert len(rows)==120
    stats = {p:{k:screen.stats(batch,k) for k in ROLES} for p,batch in groups.items()}
    exercise = {p:np.mean([t["exercise"] for t in batch if t["exercise"] is not None],axis=(0,2))
                for p,batch in groups.items()}
    sessions.base.write(RESULT,dict(rows=rows,stats=stats,exercise=exercise,cpu=pair.cpu(),
                                    pins=films.src.pins(inputs())))


if __name__=="__main__":
    main()
