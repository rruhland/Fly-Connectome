"""CL1330. Verify response identity, learned actions and optical history."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np

from . import energy_play as run, sliding_switch_score as ref, desk_coverage as cover
from .energy_play import ROOT,MODES,ROLES,model as fit
from .sliding_switch_score import report,sim,base,blend,skill
from .sliding_drop_score import size

from .edge_play_score import STEP

def check(rows,g,policy):
    model = json.loads(blend.BANK.read_text())
    initial = None
    trained = json.loads(fit.MODEL.read_text())
    motor = np.array(trained['w'])[None]
    for r in rows:
        assert r['seed'] not in trained['training']
        origin = np.asarray(r['prefix']['origin'][1:4])/STEP
        body = None
        old = origin
        delta = np.zeros(3)
        for t in r['trace']:
            u = old-origin
            low,high = np.maximum(-34,u-8),np.minimum(34,u+8)
            def bound(z):
                return np.clip(np.floor(z+.5),low,high)
            n = t['readout']
            b = bound(u+np.array(n['change'])/STEP if n else u*.75)
            x = blend.old.point(t,old,origin,delta,None)
            m = t['blend']
            assert (m is None)==(x is None)
            if x:
                alpha = blend.fraction(t['effect']['ratio'],'fresh',model)
                a = blend.old.increment(x,True)
                np.testing.assert_allclose(x,m['x'],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(a,m['change'],atol=1.e-9,rtol=0)
                assert abs(alpha-m['alpha'])<1.e-10
                np.testing.assert_array_equal(b,np.array(m['b'])/STEP)
                b = bound(b+alpha*(bound(u+a)-b))
            o = t['opening']
            active = bool(o and t['started'] and not t['stopped'])
            if active:
                speed = o['rise']/o['ratio']
                h = 30*(o['time']-t['obs']['now']-.5)+60*speed*(.57-o['ratio'])/fit.G
                active = h>=-.5
            note = t['energy']
            assert bool(note)==active,(r['seed'],t['i'],note,active)
            if active:
                if body is None:
                    body = np.array(n['weights'])[:,:3].sum(axis=1)
                    if initial is None:
                        initial = body.copy()
                    if run.MODE=='frozen':
                        body = initial
                    if run.MODE=='pooled':
                        body = np.full(3,body.mean())
                np.testing.assert_allclose(body,note['body'],atol=1.e-10,rtol=0)
                assert abs(h-note['h'])<1.e-9
                if n or x:
                    np.testing.assert_array_equal(np.array(note['raw'])/STEP,b)
                d = fit.change(motor,h,o['ratio'],speed,body,origin,u[None],delta[None])[0]
                b = bound(u+d)
                np.testing.assert_array_equal(b,np.array(note['target'])/STEP)
            now = np.array(t['issued'][1:4])/STEP
            if n or x or active:
                np.testing.assert_array_equal(now,np.clip(origin+b,-34,34),err_msg=str((r['seed'],t['i'])))
            delta,old = now-old,now


def verify(job):
    name,g = job
    with (patch.object(run,'MODE',name),patch.multiple(ref,run=run,ROLES=ROLES),
          patch.object(skill,'check',skill.check if name=='original' else check)):
        return ref.verify(g)


def audit(name):
    before = process_time()
    with ProcessPoolExecutor(4) as pool:
        jobs = [(name,g) for g in range(4)]
        output = report.earlier.panel.panel.collect(pool.map(verify,jobs),ROLES)
    records,held,h,a,c = output
    files = [Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),fit.MODEL]
    with patch.object(run,'MODE',name):
        files.extend(run.path(g) for g in range(4))
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    data = dict(records=records['online'],waits=held['online'],holds=h,detail=a,
                cpu=c+process_time()-before,pins=pins)
    (ROOT/name/'audit.json').write_text(json.dumps(data,allow_nan=False)+'\n')


def main():
    sources = [fit.ROOT/'results.json',run.prior.ROOT/'results.json',ROOT.parent/'cl1326_apparent_bounce/results.json']
    files = {*sources,Path(__file__),Path(run.__file__),Path(ref.__file__),
             *(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    earlier = report.earlier
    traces,groups,waits,d,holds,cpu = {},{},{},{},[],0.
    start = process_time()
    for name in MODES:
        path = ROOT/name/'audit.json'
        if not path.exists():
            audit(name)
        a = json.loads(path.read_text())
        files.add(path)
        for p,digest in a['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==digest
            files.add(Path(p))
        cpu += a['cpu']
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
        holds.extend(dict(r,role=name) for r in a['holds'])
        with patch.object(run,'MODE',name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
    raw = subprocess.check_output(['git','show',cover.lens.DESK])
    d.update(source=cover.lens.DESK,desk_hash=sha256(raw).hexdigest())
    real = cover.physical(raw)
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        data = [traces[name,r['seed']] for r in rows]
        s['coverage'] = cover.examine(real,data)
        s['sizes'] = [size(r) for r in data]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['weak'] = [(r['contacts'][1]['rise'] if len(r['contacts'])>=2 else 0.)
                     for r in data if r['level']==min(run.LEVEL)]
        s['prior'] = [r['optical_prior'] for r in data]
        print(name,s['all'],s['sustained'],s['coverage']['standard']['coverage'],flush=True)
    for g in range(4):
        seed = run.FIRST+g*9
        a,b = [traces[k,seed] for k in ('online','original')]
        assert a['prefix']==b['prefix']
        assert a['trace']==traces['frozen',seed]['trace']
        for x,y in zip(a['trace'],b['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                break
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in MODES[1:]}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)



if __name__=='__main__':
    import sys
    if len(sys.argv)==2 and sys.argv[1] in MODES:
        audit(sys.argv[1])
    else:
        main()
