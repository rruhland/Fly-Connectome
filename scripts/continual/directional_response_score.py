"""CL1939. Use the same transient law for the encoder and continuous blade."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import directional_response as study, impact_coverage_score as old
from .directional_response import LEVER, TICK, ROOT, RESULT
from .impact_coverage_score import pair, train, actor, motion_alternative, films, sessions

NAMES = ("rehearsal","broad","frozen_rehearsal","frozen_broad")
SOURCE = """template<class Read>
double transient(Read issued,int t,int i,double gain){
    // Negative response is already in the ordinary convolution.
    static constexpr double coeff[2][3][8]=COEFFICIENTS;
    double sum=0;
    for(int j=t;j>=0 && j>t-8;j--){
        const double d=issued(j,i)-issued(j-1,i);
        if(d<=0) continue;
        int opening=1;
        for(int k=0;k<j;k++) if(issued(k,i)<issued(k-1,i)){opening=0;break;}
        sum+=d*gain*coeff[opening][i-1][t-j];
    }
    return sum;
}
"""


def normalize(variant):
    np.testing.assert_array_equal(variant[:,:,-1],np.repeat(variant[:1,:,-1],3,axis=0))
    return variant/variant[0,:,-1,None]


@contextmanager
def runtime(curve):
    if curve is None:
        with pair.runtime() as engine:
            yield engine
        return
    z = normalize(curve)
    extra = json.dumps((z[1:,:,:8]-z[:1,:,:8]).tolist()).replace("[","{").replace("]","}")
    header = SOURCE.replace("COEFFICIENTS",extra)
    body = pair.run.CPP.read_text()
    find = "q[i]=tick*(p[111+i]"
    assert body.count(find)==1
    body = body.replace(find,"""current+=transient([&](int j,int a){return u(j,a-1);},t,i+1,w[8]);
            """+find)
    blade = pair.probe()
    find = "mid[i]=s.ready[i]+b*rad*tick;"
    assert blade.count(find)==1
    blade = blade.replace(find,"""a+=transient(issued,j,i,w[8]);
            b+=transient(issued,j-1,i,w[8]);
            """+find)
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/"response.cpp"
        file.write_text(header+body)
        with patch.object(pair.run,"CPP",file),patch.object(pair,"probe",lambda:header+blade),pair.runtime() as engine:
            yield engine


def measured(p,tape,curve):
    q = motion_alternative.measured(p,tape)
    if curve is not None:
        # Independent signed step superposition for all pitch responses.
        inert = p.copy()
        inert[31:58] = 0.
        wave = motion_alternative.measured(inert,tape)
        origin = p[111:114]
        gain = p[39:58:9]
        du = np.diff(tape[:,1:4],axis=0,prepend=origin[None])
        y = study.predict(du,normalize(curve)*gain[:,None])
        q[1:,1:4] = (origin*gain+y)*TICK+wave[1:,1:4]
    return q


def evaluate(arguments,curve,wave,w,play,sim):
    law,i,film,e,ref = arguments
    p = e["p"][0].copy()
    if not wave:
        p[106] = 0.
    if curve is not None:
        p[31:58] = (normalize(curve)[0]*p[39:58:9,None]).ravel()
    e = dict(e,p=[p])
    x = np.vstack([e["control"][None],actor.apply(e["control"],e["horizon"],w[None])])
    start = e["r"]["start"]
    out = dict(i=i,panel=law,start=start,stop=e["stop"])
    if start is None:
        assert not ref["n"]
    counter = iter(NAMES)
    for mode in ("carry","fixed"):
        u,q,slots = train.grade.evaluate(e,film,x,play,sim,mode)
        if wave and curve is None and mode=="carry":
            np.testing.assert_array_equal(u[0],e["tape"])
            np.testing.assert_array_equal(slots[0]["shifts"],ref["shifts"])
            np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in film["trace"][16:]],atol=1.e-8,rtol=0.)
        for j,s in enumerate(slots):
            calculated = measured(p,u[j],curve)
            np.testing.assert_allclose(q[j],calculated[:-1,1:4],atol=1.e-8,rtol=0.)
            reads,opening,travel = [],[],None
            if start is not None:
                reads = (q[j,start:start+6]-q[j,start])@LEVER
                opening = study.signed(np.diff(u[j,:,1:4],axis=0,prepend=p[None,111:114]))[2].sum(0)
                stop = e["stop"]
                if stop<len(u[j]):
                    tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
                    travel = np.linalg.norm(np.diff(measured(p,tape,curve)[stop:stop+16],axis=0),axis=1).sum()
            s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
            out[next(counter)] = dict(s,reads=reads,opening=opening,pitch=u[j,:,1:4].astype(int),complete=travel)
    return out


def report(rows,k):
    stats = train.grade.stats([dict(r,base=r["rehearsal"]) for r in rows],k)
    return dict(stats,pass_set=[r["i"] for r in rows if r[k]["n"]],
                pairs=[r["i"] for r in rows if r[k]["n"]>=2],
                opening=sum(any(r[k]["opening"]) for r in rows))


def main():
    files = [ROOT/"PROTOCOL.md",study.BASE,old.MODEL,old.prior.fitpath("rehearsal"),Path(__file__),
             pair.run.CPP,*(Path(m.__file__) for m in (study,study.desk,train,train.grade,old,actor,old.weak,
             old.prior,pair,pair.common,pair.run,pair.fit.motor,motion_alternative,pair.fit.law))]
    desk,variants = study.archive()
    w = np.array(pair.read(old.MODEL)["models"]["broad"]["w"])
    examples = list(old.challenge(old.weak,files))
    assert len(examples)==24
    rows,stats = {},{}
    for name,curve in dict(original=None,**variants).items():
        with runtime(curve) as (play,sim):
            for wave in (True,False):
                key = name if wave else name+"_plain"
                group = rows[key] = [evaluate(ex,curve,wave,w,play,sim) for ex in examples]
                stats[key] = {k:report(group,k) for k in NAMES}
                print(key,[[int(s["n"]),int(s["reach"][0])] for s in stats[key].values()],pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(desk=desk,curves=variants,rows=rows,report=stats,
                        pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
