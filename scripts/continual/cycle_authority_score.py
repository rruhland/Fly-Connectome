"""CL358. Verify warnings, revised commands and opportunity in matched offers."""
from pathlib import Path
import numpy as np
from . import cycle_authority as job
from .cycle_authority import ROOT,ROLES,source,motor,old,digest,_read,_write


def profile(rows):
    active = [r for r in rows if r['alert'] is not None]
    margin = [r['outcomes'][0]['tick']-r['alert']['t'] for r in active if r['outcomes'][0]['hit']]
    assert all(v>0 for v in margin)
    def saved(r,stable=False):
        return (not r['outcomes'][0]['side'] and any(v['stable'] if stable else v['side']
                                                     for v in r['outcomes'][1:]))
    return dict(n=len(rows),warn=len(active),lead=np.percentile(margin,[0,25,50,75,100]).tolist(),
          before4=sum(m>=4 for m in margin),before2=sum(m>=2 for m in margin),
          legal=sum(bool(r['outcomes'][0]['side']) for r in rows),
          fault_warn=sum(not r['outcomes'][0]['side'] for r in active),
          saves=sum(saved(r) for r in rows),stable_saves=sum(saved(r,True) for r in rows),
          any_displaced=sum(bool(r['outcomes'][0]['side']) and
                            any(not v['side'] for v in r['outcomes'][1:]) for r in rows),
          opportunities=[[r['id'],r['leg'],saved(r,True)] for r in rows if saved(r)])


def compare(rows,j):
    pairs = [(r['outcomes'][0],r['outcomes'][j]) for r in rows]
    common = [(a,b) for r,(a,b) in zip(rows,pairs,strict=True) if r['alert'] and a['hit'] and b['hit']]
    change = np.array([np.linalg.norm(np.subtract(b['exit'],a['exit'])) for a,b in common])
    return dict(hit=sum(b['hit'] for a,b in pairs),legal=sum(bool(b['side']) for a,b in pairs),
          target=sum(r['outcomes'][j]['side']==r['sign'] for r in rows),stable=sum(b['stable'] for a,b in pairs),
          saved=sum(bool(b['side']) and not a['side'] for a,b in pairs),
          lost=sum(bool(a['side']) and not b['side'] for a,b in pairs),common=len(common),
          departure=float(np.median(change)),over_10cm_s=int((change>.10).sum()),
          speed=float(np.median([b['speed']-a['speed'] for a,b in common])))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__)}
    arm,player,shift = body.Arm(),motor.Motor(False),old.load_shift()
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        for row,(s,p,cue,j,r,h) in zip(data['rows'],source.cases(slot,files),strict=True):
            assert (row['id'],row['leg'],row['sign'],row['panel'])==(p['card']['id'],j,r['sign'],slot//2)
            alert,u = job.issue(arm,shift,player,p,cue,r,h)
            assert row['alert']==alert
            np.testing.assert_array_equal(u,np.array(row['u'])[row['ix']])
            if alert is not None:
                k = alert['t']
                np.testing.assert_array_equal(u[:,:k],np.broadcast_to(u[0,:k],u[:,:k].shape))
                np.testing.assert_array_equal(u[:,k],np.clip(u[0,k]+.32*job.AXES,-.8,.8))
            for i,index in enumerate(row['ix']):
                assert row['outcomes'][i]==row['outcomes'][row['ix'].index(index)]
            old.check(p,j,row['outcomes'][0])
            rows.append(row)
    assert len(rows)==70
    scores = {role:compare(rows,j) for j,role in enumerate(ROLES)}
    panels = [profile([r for r in rows if r['panel']==k]) for k in (0,1)]
    total = profile(rows)
    passed = (total['saves']>=6 and total['stable_saves']>=4 and
              all(p['saves']>=2 and p['stable_saves']>=1 for p in panels))
    return dict(cpu=cpu,branches=sum(r['branches'] for r in rows),panels=panels,total=total,
          scores=scores,passed=passed,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['total'],d['passed'])
    for v in d['panels']:
        print(v['saves'],v['stable_saves'])
    for k,v in d['scores'].items():
        print(k,*[v[i] for i in ('hit','legal','target','stable','saved','lost')],round(v['departure'],3))
