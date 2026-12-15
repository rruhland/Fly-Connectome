"""CL141. Verify continuous estimates, first drops and unchanged table predictions."""
from pathlib import Path
import sys
import numpy as np
from . import visual_calibration as run
from .visual_calibration import ROOT,ROLES,TOOLS,SEED,CAP,PHYSICS,drop,old,prior,_read,_write,digest


def decisions(frame,models,last,points,samples):
    x = run.feature(frame)
    amounts = run.choose(frame,models,last)
    predictions = {}
    for n,snapshot in zip((4,8,16),points,strict=True):
        m = run.Memory()
        vars(m).update(snapshot)
        v = m.predict(x)
        # Cross-check the online estimate by an ordinary two-column batch fit.
        pairs = [(s['axis'],u[2]) for s in samples[:n] for u in s['events']]
        z,y = np.array(pairs).T
        if np.ptp(z)==0.:
            check = y.mean()
        else:
            fit = np.linalg.lstsq(np.column_stack((np.ones(len(y)),z)),y,rcond=None)[0]
            check = np.clip(fit@[1.,x],-.24,.24)
        np.testing.assert_allclose(v,check,rtol=0.,atol=1.e-10)
        predictions[str(n)] = v
    assert amounts['carry']==predictions['16']
    return x,amounts,predictions


def evaluate(rows):
    results = {}
    for role in ROLES:
        trials = [r['trials'][role] for r in rows]
        counts = [v['flights'] for v in trials]
        results[role] = dict(counts=counts,median=float(np.median(counts)),
                             active=sum(t['end'] is None for t in trials),tens=sum(x>=10 for x in counts),
                             angle_mae=float(np.mean([abs(r['trials'][role]['angle']-r['truth']) for r in rows])))
    n = results['carry']['tens']
    return dict(stats=results,advance=n>=3 and all(n-results[k]['tens']>=2 for k in ('zero','signed','last')),
                both=all(n>results[k]['tens'] for k in ('wins','faults')),
                adaptation=n>results['locked']['tens'],
                curve={str(k):float(np.mean([abs(r['curve'][str(k)]-r['truth']) for r in rows])) for k in (4,8,16)})


def report(reissue=False):
    if reissue:
        sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
        from scripts.experimental import tt2380_wrist_timing as study
        assert prior.s.report()==_read(run.live.ROOT/'results.json')
    files = {Path(__file__),Path(run.__file__),run.PLAN}
    models,last,samples,points = run.train(files)
    def probe():
        return [models['carry'].predict(s['axis']) for s in samples]
    before = probe()
    rows,cpu = [],0.
    for slot,truth in enumerate(TOOLS):
        meta = ROOT/f'run-{slot}.json'
        path = ROOT/f'first-{slot}.npz'
        files.update([meta,path])
        info = _read(meta)
        assert all(digest(k)==v for k,v in info['pins'].items())
        cpu += info['cpu']
        with np.load(path) as f:
            axis,choices,predictions = decisions(f['rgb'],models,last,points,samples)
        choices['exact'] = truth
        trials = {}
        profile = PHYSICS[slot%2]
        first = None
        for role in ROLES:
            record = ROOT/f'{slot}-{role}.json.gz'
            files.add(record)
            assert info['pins'][str(record)]==digest(record)
            d = _read(record)
            t = d['trial']
            assert d['method']==role and d['amount']==choices[role] and d['act']==0
            assert d['role']==('frozen' if role=='locked' else 'carry')
            assert t['view']=='wrist' and t['seed']==SEED+slot
            assert all(v==t['physics'][k] for k,v in profile.items())
            assert all(v==profile.get(k,1.) for k,v in t['physics'].items())
            assert t['ticks']==len(d['history'])==len(t['actions'])<=CAP
            assert t['ticks']==CAP or t['reason']
            assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
            if first is None:
                first = d['history'][0]
            assert first==d['history'][0]
            if reissue:
                with old.controller(d['amount']):
                    drop.j.reissue(study,d)
            if role=='locked':
                assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
            proof = d['proof']
            verified = [k for k,_ in proof['verified']]
            assert len(verified)==t['score'] and proof['blade_gripper_m']>0 and proof['nearest'][2]>0
            trials[role] = dict(flights=drop.j.s.base.consecutive(verified),total=t['score'],ticks=t['ticks'],
                         end=t['reason'],angle=d['amount'],rise_mm=drop.j.s.feedback.first_flight(d),
                         clearance_mm=1000*proof['blade_gripper_m'],final=d['final'])
        rows.append(dict(slot=slot,truth=truth,axis=axis,curve=predictions,profile=profile,trials=trials))
    assert before==probe()
    return dict(**evaluate(rows),rows=rows,samples=samples,checkpoints=points,table_probe=before,
                states={k:vars(m) for k,m in models.items()},cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report(True)
    _write(ROOT/'results.json',out)
    print(out['advance'],out['both'],out['adaptation'],out['cpu'],out['curve'])
    for name,stats in out['stats'].items():
        print(name,stats)
