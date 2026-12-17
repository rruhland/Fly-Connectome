"""CL416. Reconstruct short practice, replay all policy outputs and score native effects."""
from pathlib import Path
import numpy as np
from . import pulse_trials as trial,motion_span_score as audit
from .pulse_trials import ROOT,skill,table,job,digest,_read,_write
from .pulse_feedback import ROLES


def stats(rows):
    legal = np.array([[bool(v['side']) for v in r['outcomes']] for r in rows])
    stable = np.array([[v['stable'] for v in r['outcomes']] for r in rows])
    hit = np.array([[v['hit'] for v in r['outcomes']] for r in rows])
    assert not (stable&~legal).any() and not (legal&~hit).any()
    j = ROLES.index('cold')
    def moved(r):
        order = [j]+list(range(len(ROLES)))
        return audit.movement(dict(encoders=np.array(r['encoders'])[order],
            outcomes=[r['outcomes'][i] for i in order]))[1:]
    change = np.stack([moved(r) for r in rows])
    def ids(mask):
        return [[r['id'],r['leg']] for r,k in zip(rows,mask,strict=True) if k]
    result = {}
    for i,k in enumerate(ROLES):
        result[k] = dict(n=len(rows),legal=int(legal[:,i].sum()),stable=int(stable[:,i].sum()),hit=int(hit[:,i].sum()),
            peak=float(np.median(change[:,i])),saves=ids(legal[:,i]&~legal[:,j]),
            lost=ids(~legal[:,i]&legal[:,j]),rescues=ids(stable[:,i]&~legal[:,j]&(change[:,i]>=.03)),
            vs_fixed=dict(saves=ids(legal[:,i]&~legal[:,6]),lost=ids(~legal[:,i]&legal[:,6])))
    return result


def assess(d):
    v = d['all']
    def ahead(a,b):
        return all(v[a][m]>v[b][m] for m in ('legal','stable'))
    def beats(a,b,key):
        return d[key][a]['legal']>d[key][b]['legal']
    def learned(k):
        return (v[k]['legal']>=v['cold']['legal']+4 and v[k]['stable']>=v['cold']['stable']+3 and
                len(v[k]['rescues'])>=3 and all(beats(k,'cold',g) for g in ('normal','delay')))
    retain = {k:learned(k) for k in ('sustain','scatter','reach','early')}
    causal = retain['sustain'] and ahead('sustain','broken')
    structured = causal and all(beats('sustain',k,'all') and
        sum(beats('sustain',k,str(s)) for s in range(4))>=3 for k in ('scatter','reach'))
    return dict(acquisition=retain,causal=causal,structured=structured,
                simple=causal and all(ahead('sustain',k) for k in ('fixed','lag')))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(trial.__file__),Path(audit.__file__)}
    player = table.Player(body.Arm(),'cold',table.skill.Policy(job.motor.Motor(False).limits[0]))
    limits = player.bank.limits
    cells,practice = [],[]
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        e = d['practice']
        (uid,s,h,sign),samples = trial.inputs(slot,files)
        assert d['delay']==slot//2*2 and uid==e['id']
        u = trial.explore(player,uid,h,sign)
        np.testing.assert_array_equal(u,e['commands'])
        f = trial.train(limits,h,u,e)
        for k,v in f.items():
            np.testing.assert_array_equal(v,e['filters'][k])
        weights = skill.weights(f)
        q = np.concatenate([np.tile(h['q'],(3,1,1)),np.array(e['encoders'])],axis=1)
        practice.append(dict(id=uid,fit_ns=e['fit_ns'],cpu=d['cpu'],energy=np.sum(u*u,axis=(1,2)).tolist(),
            travel=np.abs(np.diff(q,axis=1)).sum(axis=(1,2)).tolist(),lag=f['lag'],g=e['filters']['sustain'],
            branches=e['branches']+sum(r['branches'] for r in d['rows'])))
        for r,(i,j,uid,s,h,sign) in zip(d['rows'],samples,strict=True):
            assert (r['i'],r['leg'],r['id'])==(i,j,uid)
            commands = trial.commands(weights,player,h,sign)
            np.testing.assert_array_equal(commands,r['commands'])
            targets = np.asarray(h['ref'])+np.cumsum(commands*limits[0,:5],axis=1)
            assert abs(commands).max()<=.8 and abs(skill.sensor.encoder(targets)-targets).max()<1e-12
            assert (targets>=limits[1,:5]-1e-12).all() and (targets<=limits[2,:5]+1e-12).all()
        cells.append(d['rows'])
    rows = sum(cells,[])
    assert len({v['id'] for v in practice})==4 and len(rows)==136
    assert {v['id'] for v in practice}.isdisjoint(r['id'] for r in rows)
    groups = {str(i):stats(c) for i,c in enumerate(cells)}
    groups.update(all=stats(rows),normal=stats(cells[0]+cells[1]),delay=stats(cells[2]+cells[3]),
                  first=stats([r for r in rows if r['leg']==0]),later=stats([r for r in rows if r['leg']]))
    return dict(practice=practice,groups=groups,decision=assess(groups),
        latency=np.percentile([r['ns']/1.e6 for r in rows],[50,99,100]).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for k,v in d['groups'].items():
        print(k,[(x['legal'],x['stable'],len(x['rescues'])) for x in v.values()])
    print(d['decision'],d['latency'])
    for p in d['practice']:
        print(p['id'],p['cpu'],np.round(p['g'],3),np.round(p['energy'],2),p['lag'])
