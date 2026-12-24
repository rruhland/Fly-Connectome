import json
import subprocess
from scripts.continual import retrospective_score as audit


def test_histories():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    g,w,h=audit.load(False)
    assert dict(audit.grade(g,w),groups=g,hashes=h,waits=w)==d
    assert all(len(rows)==24 for rows in g.values())
    for rows in w.values():
        assert len(rows)==4 and not any(r['wrote'] or r['allowed'] or r['updates'] for r in rows)


def test_restore_and_wait():
    sim=audit.sim
    s=audit.study
    for role in ['carry','shift']:
        a,held,b=sim.play.read(s.path(role,2))[1:4]
        assert a['memory']==held['memory'] and b['memory']!=held['memory']
        with sim.play.engine(s.SCRIPT) as engine:
            step=sim.motor.prior.exchange(s.exchange(engine,held['memory']),b['sign'],b['swap'])
            for r in b['trace']:
                out=step(role if r['i']==-15 else None,r['obs'])
                out.pop('steps')
                assert all(r[k]==v for k,v in out.items())
            assert engine('save',None)==b['memory']


def test_lag_permutation_and_delayed_learning():
    subprocess.run(['node','-e',"""
      const {Retrospective,kernels}=require('./scripts/continual/retrospective.cjs');
      const assert=require('node:assert/strict');
      const a=kernels(false),b=kernels(true);
      const sum=x=>x.reduce((s,v)=>s+v);
      for(let i=0;i<3;i++){
        assert.notDeepEqual(a[i].w,b[i].w);
        assert.deepEqual(a[i].w.slice().sort(),b[i].w.slice().sort());
        assert(Math.abs(sum(a[i].lift)-sum(b[i].lift))<1e-10);
      }
      const obj=new Retrospective('carry');
      for(let j=0;j<=5;j++){
        obj.observe([0,0,0]);
        if(j<3) obj.read({change:[0,0,0],pending:[0,0]},[[0],[0],[0]],2.8-j,0,.25);
        obj.accept([0,0,0]);
        assert.equal(obj.memory.n,Number(j>=4));
      }
      assert(obj.theta.some(x=>x!==0));
    """],check=True)
