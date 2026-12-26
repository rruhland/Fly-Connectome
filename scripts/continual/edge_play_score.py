"""CL1260. Verify both direct increments and the side correction at each tick."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
import numpy as np

from . import edge_play as run,drop_start_score as base,edge_track
from .edge_play import ROOT,ROLES
from .drop_start_score import original,linear,paired,sim,earlier,blend,prior
from .first_write_frontier import STEP,LEVER


def lateral(note,y,u,before,reverse):
    h = note['h']
    w = np.array(note['weights'])
    p = w@np.clip(h-np.arange(8),0,1)
    v = LEVER*.03*np.array([np.interp(h-.5,np.arange(8),k) for k in w])
    predicted = note['pending'][0]+p@(before-u)*STEP
    target = -np.sign(y)*min(2.,(abs(y)-.03)/.015)
    need = np.sign(target)*max(0.,np.sign(target)*(target-predicted))
    # Same constrained correction via a dense two-output least squares solve.
    a = np.vstack((p,v))
    change = a.T@np.linalg.solve(a@a.T+np.diag([.35**2,.008**2]),[need,0.])
    extra = change/max(STEP,np.max(abs(change))/2)
    if reverse:
        extra *= -1
    return predicted,target,extra


def commands(r):
    model = json.loads(blend.BANK.read_text())
    eye = edge_track.Track(r['delay_ms']*.001)
    old = origin = np.array(r['prefix']['origin'][1:4])/STEP
    delta = np.zeros(3)
    actions = []
    for t in r['trace']:
        n = t['readout']
        x = blend.old.point(t,old,origin,delta,None)
        m = t['blend']
        assert (m is None)==(x is None)
        u = old-origin
        low,high = np.maximum(-34,u-8),np.minimum(34,u+8)
        def bound(v):
            return np.clip(np.floor(v+.5),low,high)
        b = bound(u+np.array(n['change'])/STEP if n else .75*u)
        if x:
            alpha = blend.fraction(t['effect']['ratio'],'fresh',model)
            change = blend.old.increment(x,True)
            np.testing.assert_allclose(x,m['x'],atol=1.e-10,rtol=0)
            assert abs(alpha-m['alpha'])<1.e-10
            np.testing.assert_allclose(change,m['change'],atol=1.e-9,rtol=0)
            np.testing.assert_array_equal(b,np.asarray(m['b'])/STEP)
            b = bound(b+alpha*(bound(u+change)-b))
        y = eye.observe(t['obs']).get('track')
        side = t['side']
        active = bool(n and y is not None and abs(y)>.03 and 2<=n['h']<=6)
        assert active==bool(side),(r['seed'],t['i'],y,n and n['h'],side)
        if active:
            pred,target,extra = lateral(n,y,u,b,r['role']=='reverse')
            np.testing.assert_allclose([pred,target,y],[side[j] for j in ('predicted','target','y')],atol=1.e-9,rtol=0)
            np.testing.assert_array_equal(b,np.array(side['before'])/STEP)
            actual = bound(b+extra)
            np.testing.assert_array_equal(actual,np.array(side['after'])/STEP)
            assert max(abs(actual-b))<=2
            effective = np.clip(actual+origin,-34,34)-np.clip(b+origin,-34,34)
            if np.any(effective):
                actions.append(dict(i=t['i'],y=y,extra=effective.tolist(),h=n['h'],pred=pred,target=target))
            b = actual
        now = np.array(t['issued'][1:4])/STEP
        if n or x:
            np.testing.assert_array_equal(now,np.clip(origin+b,-34,34))
        delta,old = now-old,now
    return actions


def audit(history,g,role):
    return base.check([dict(r,role='balanced') for r in history],g,role)


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),patch.object(prior,'audit',audit),
          patch.object(prior.quiet.audit,'blade',base.geometry),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='balanced']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        audit(rows,g,'shared')
        assert not any(t['started'] for t in rows[-1]['trace'])
        changed = False
        for j,(r,b) in enumerate(zip(rows,ref,strict=True)):
            assert r['seed']==125301+g*9+j and r['level']==run.level(g,j)
            assert all(r[f]==b[f] for f in ('seed','offer','level','angle','release_z','framing','warm'))
            actions = commands(r)
            assert j<8 or not actions
            if k=='startup' or changed:
                continue
            assert r['prefix']==b['prefix']
            for t,u in zip(r['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert actions[0]['i']==t['i']
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def finish():
    dest = ROOT/'results.json'
    d = json.loads(dest.read_text())
    actions = {k:{} for k in ROLES}
    for g in range(4):
        for r in sim.play.read(run.path(g)):
            if r['offer']<8:
                actions[r['role']][str(r['seed'])] = commands(r)
    for k,s in d['statistics'].items():
        group = d['groups'][k]
        s['exits'] = [r['seed'] for r in group if r['end']=='edge' and r['active'][1:3]==[True,True]]
        s['release'] = {name:base.count([r for r in group if r['offer'] in ids]) for name,ids in
                        dict(first=[0],second=[1],changed=[2,3,4],back=[5,6,7]).items()}
        if k in ROLES:
            s['adjustments'] = actions[k]
            print(k,sum(map(bool,actions[k].values())),sum(map(len,actions[k].values())),s['exits'])
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


def main():
    src = run.prior.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),Path(base.__file__),
             Path(edge_track.__file__),ROOT/'PROTOCOL.md',src,
             *map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(balanced=run.prior),'blend')
    finish()


if __name__=='__main__':
    main()
