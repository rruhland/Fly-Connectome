from hashlib import sha256
import json
import subprocess
from scripts.continual import clock_ceiling as study


def test_clock_is_only_on_fitted_forecast():
    js="""
    const {adjust}=require("./scripts/continual/clock_ceiling.cjs");
    const e={observe:(stamp,q,fit)=>[stamp,q,fit]};
    adjust(e,.060);
    console.log(JSON.stringify([e.observe(.421,[1],{time:.5,velocity:[0,0,-1]}),e.observe(.5,[2],null)]));
    """
    a,b=json.loads(subprocess.check_output(['node','-e',js],text=True))
    assert a[:2]==[.421,[1]] and a[2]['velocity']==[0,0,-1]
    assert abs(a[2]['time']-(.5+1/30-.06))<1.e-12
    assert b==[.5,[2],None]


def test_exact_timing_evaluation():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items())
    assert all(v==d[k] for k,v in study.grade(d['groups'],d['waits']).items())
    assert d['ages']==list(study.ages(range(6)))
    assert d['passed'] and d['effects']['body']['net']==d['effects']['body']['triple']==3
    for g in range(6):
        b=[r for r in study.sim.play.read(study.desk.panel.path(g)) if r['role']=='body']
        for role in study.ROLES:
            for x,y in zip(b,study.sim.play.read(study.ROOT/f'{role}-{g}.json.gz'),strict=True):
                assert x['seed']==y['seed'] and x['prefix']==y['prefix']
                for p,q in zip(x['trace'],y['trace'],strict=True):
                    assert p['started']==q['started']
                    if p['started']:
                        break
                    assert p==q
