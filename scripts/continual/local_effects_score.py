"""CL346. Matched motor effects, displaced returns and achievable outcomes."""
from pathlib import Path
import numpy as np
from . import local_effects as job, drive_intervention as earlier
from .local_effects import ROOT,ROLES,digest,_read,_write


def stats(rows,j):
    def counts(mask):
        return [int(np.sum(mask & (group==k))) for k in (0,1)]
    group = np.array([r['panel'] for r in rows])
    out = [r['outcomes'][j] for r in rows]
    v = np.array([bool(t['side']) for t in out])
    prior = np.array([bool(r['outcomes'][0]['side']) for r in rows])
    opening = np.array([r['leg']==0 for r in rows])
    short = np.array([r['short'] for r in rows])
    common = [(t,r['outcomes'][0]) for t,r in zip(out,rows,strict=True) if t['hit'] and r['outcomes'][0]['hit']]
    delta = {k:float(np.median([a[k]-b[k] for a,b in common])) for k in
             ('elevation','speed','forward','vertical','radial','tick')}
    return dict(hit=sum(t['hit'] for t in out),legal=int(v.sum()),groups=counts(v),short=counts(v&short),
        first=int(np.sum(v&opening)),later=int(np.sum(v&~opening)),
        target=sum(t['side']==r['sign'] for r,t in zip(rows,out,strict=True)),stable=sum(t['stable'] for t in out),
        saved=int(np.sum(v&~prior)),displaced=int(np.sum(prior&~v)),common=len(common),delta=delta)


def opportunity(rows,axes):
    good = [r for r in rows if any(r['outcomes'][i]['stable'] for i in axes)]
    shorts = [r for r in good if r['short']]
    return dict(n=len(good),saved=sum(not r['outcomes'][0]['side'] for r in good),
              short=len(shorts),panels=[sum(r['panel']==p for r in shorts) for p in (0,1)],
              short_first=sum(r['leg']==0 for r in shorts))


def evaluate(rows):
    scores = {k:stats(rows,j) for j,k in enumerate(ROLES)}
    available = {k:opportunity(rows,ids) for k,ids in dict(
         lift=(1,2),drive=(3,4),single=range(1,5),both=range(5,9),any=range(9)).items()}
    total = available['any']
    delta = lambda role,key:scores[role]['delta'][key]
    gates = dict(coverage=total['short']>=6 and min(total['panels'])>=2,
              lift=min(delta('lift','elevation'),-delta('lower','elevation'))>=.025,
              drive=min(delta('drive','speed'),-delta('brake','speed'))>=.08)
    simple = [k for k in ('lift','drive') if gates[k] and available[k]['short']>=.8*total['short']]
    return dict(scores=scores,available=available,gates=gates,simple=simple)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__),earlier.ROOT/'results.json'}
    prior = {r['id']:r['outcomes'][0] for r in _read(earlier.ROOT/'results.json')['rows']}
    player,arm,shift = job.motor.Motor(False),body.Arm(),job.load_shift()
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']+_read(ROOT/f'cuts-{slot}.json')['cpu']
        for r,(s,p,t,j,req,h) in zip(d['rows'],job.source.cases(slot,files),strict=True):
            assert (r['id'],r['leg'],r['clock'],r['sign'])==(p['card']['id'],j,req['clock'],req['sign'])
            u = job.commands(player,h,job.requests(player,arm,shift,h,req))
            np.testing.assert_array_equal(u,r['u'])
            n = min(int(req['clock']),len(p['actions'])-t,46)
            if 'recovery' in req:
                n = min(n,req['recovery']-req['tick'])
            np.testing.assert_array_equal(u[0,:n],np.array(p['actions'][t:t+n])[:,:5])
            v = r['outcomes'][0]
            job.check(p,j,v)
            if j==0:
                old = prior.pop(r['id'])
                assert (v['hit'],v['side'])==(old['hit'],old['side'])
            short = not v['side'] and p['terminal']['reason']=='own_half'
            rows.append(dict(r,panel=slot//2,short=short))
    assert not prior and len(rows)==70 and sum(r['short'] for r in rows)==20
    return dict(**evaluate(rows),cpu=cpu,branches=sum(r['branches'] for r in rows),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['available'],d['gates'],d['simple'])
    for k,v in d['scores'].items():
        print(k,v['hit'],v['legal'],v['first'],v['stable'],v['target'],v['saved'],v['displaced'],v['short'],
           np.round(list(v['delta'].values()),4))
