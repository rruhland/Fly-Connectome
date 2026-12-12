"""Recover the public wrist reversal and encoder history before the missed rise."""
from pathlib import Path
from types import SimpleNamespace
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2061_switch_audit as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2120_wrist_response')
M,E,T = A.M,A.E,A.T


def replay(d,nominal,lens):
    role = d['role']
    actor = M.player(nominal,np.asarray(d['limits']),lens,'static' if role=='static' else 'motor')
    model = actor.bounce
    state = d['before']['bounce']
    model.e,model.trials = state['e'],state['trials']
    assert model.state()==state
    actor.begin('bounce')
    estimates = []
    for (obs,q,ref,x),u in zip(d['history'],d['trial']['actions'],strict=True):
        sight = None if obs is None else SimpleNamespace(center=np.asarray(obs[:2]),radius=obs[2])
        estimates.append(model.e)
        assert actor.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()==u
        assert actor.history[-1][-1]==x
    assert model.state()==d['after']['bounce']
    return model,estimates


def report():
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    lens = T.F.calibrate()['checkpoint']
    files = [Path(__file__),Path(M.__file__),Path(T.__file__),Path(A.__file__),A.ROOT/'summary.json',E.PLAN]
    results = {}
    for role in E.ROLES:
        f = E.ROOT/f'X-{role}.json.gz'
        files.append(f)
        d = _read(f)
        model,estimates = replay(d,nominal,lens)
        events = d['trial']['events']
        contacts = [e for e in events if e['kind']=='contact']
        awards = {e['index']:e['rise'] for e in events if e['kind']=='bounce'}
        rows = []
        for j,(i,vin,speed,out,obs) in enumerate(model.hits):
            if i<2 or i+2>=len(model.memory):
                continue
            c = min(contacts,key=lambda e:abs(e['step']-i))
            if abs(c['step']-i)>2:
                continue
            y = [d['history'][k][-1] for k in range(i-2,i+3)]
            h = [None if x is None else x[2] for x in y]
            z = [float(m[2]) for m in model.memory[i-2:i+3]]
            rows.append(dict(tick=i,index=c['index'],offset=c['step']-i,estimate=estimates[i],
                vin=float(vin),speed=float(speed),vz=float(out[2]),response=float(obs),
                height=h,blade=z,award=awards.get(c['index'])))
        results[role] = dict(public_reversals=len(model.hits),matched=rows,contacts=len(contacts),
            awards=len(awards),updates=model.updates,initial=d['before']['bounce']['e'])
    return dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},runs=results)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['runs'].items():
        print(k,v['public_reversals'],v['contacts'],[(r['index'],round(r['speed'],3),
            round(r['vz'],3),round(r['estimate'],3),round(r['award'] or 0,3)) for r in v['matched'][:5]])
