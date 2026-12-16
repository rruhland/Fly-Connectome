"""Verify conditional rescues and regular and altered-table comparisons."""
from pathlib import Path
import numpy as np
from . import separate_surprises as study,separate_trials as trials,continual_arrival_trials as prior
from .separate_surprises import ROOT,ROLES,motor,digest,_read,_write


def openings(arm,actor,files):
    rows = []
    cpu = 0.
    for slot,(p,r,states) in enumerate(study.reconstruct(actor,files)):
        src = ROOT/f'opening-{slot}.json.gz'
        files.add(src)
        d = _read(src)
        assert d['states']==states and d['launch']==p['card']['id']
        assert all(digest(f)==v for f,v in d['pins'].items())
        cpu += d['cpu']
        sides = []
        for k,z,state in zip(ROLES,d['cases'],states,strict=True):
            player = study.source.Rally(arm,True)
            player.player.memory = study.Fixed(state)
            player.begin(r['sign'])
            player.point()
            assert k==z['role']
            for i,((receipt,x,q,ref),u) in enumerate(z['history']):
                cmd = player.step(receipt,x,np.array(q),np.array(ref))
                np.testing.assert_array_equal(np.r_[cmd,0.],u)
                if k=='actual':
                    assert p['actions'][i]==u and p['obs'][i]==[receipt,x,q,ref]
            assert z['events'][-1]['step']==len(z['history'])
            won = next((e for e in z['events'] if e['kind']=='legal_return' and e['side']==1
                        and e['step']>r['tick']),None)
            assert z['side']==((1 if won['location'][0]>=0 else -1) if won else 0)
            sides.append(z['side'])
        rows.append(dict(launch=d['launch'],sides=sides,states=states))
    return rows,cpu


def stats(rows):
    y = np.asarray([r['sides'] for r in rows])
    mask = y!=0
    p = np.array([r['panel'] for r in rows])
    return {k:dict(legal=int(mask[:,i].sum()),target=int(sum(y[:,i]==[r['sign'] for r in rows])),
                   stable=sum(r['stable'][i] for r in rows),
                   gained=int((mask[:,1]&~mask[:,i]).sum()),lost=int((mask[:,i]&~mask[:,1]).sum()),
                   groups=[int(mask[p==j,i].sum()) for j in range(3)],
                   curve=[int(sum(bool(r['sides'][i]) for r in rows if l<=r['n']<h))
                          for l,h in ((0,1),(1,2),(2,5),(5,16))])
            for i,k in enumerate(ROLES)}


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(study.__file__),Path(trials.__file__)}
    arm,actor = body.Arm(),motor.Motor(False)
    opening,cpu = openings(arm,actor,files)
    inputs = [(p,r,t) for p,s,r,_,t in trials.base.source.inputs(files)]
    launches = {r['launch'] for _,r,_ in inputs}
    assert len(launches)==len(inputs)==40
    rows = []
    for slot in range(4):
        src = ROOT/f'case-{slot}.json.gz'
        original = prior.ROOT/src.name
        files.update((src,original))
        d,o = _read(src),_read(original)
        assert all(digest(f)==v for f,v in d['pins'].items())
        mode,sign = d['mode'],d['sign']
        assert (mode,sign)==(('regular','muted')[slot//2],(-1,1)[slot%2])
        cpu += d['cpu']
        for group in range(3):
            streams = [study.Memory(k) for k in ROLES]
            archive = [(r,t) for p,r,t in inputs if p==group]
            current,old = [[r for r in z['rows'] if r['panel']==group] for z in (d,o)]
            for n,(r,b,(a,t)) in enumerate(zip(current,old,archive,strict=True)):
                assert r['launch']==a['launch']==b['launch'] and r['h']==a['h']
                u,f,x = study.policy.decisions(actor,arm,r['h'],streams,sign)
                np.testing.assert_array_equal(u,np.asarray(r['u'])[r['index']])
                for i,k in ((0,'empirical'),(2,'reset')):
                    j = study.policy.ROLES.index(k)
                    np.testing.assert_array_equal(u[i],b['u'][b['index'][j]])
                    assert all(r[key][i]==b[key][j] for key in ('sides','hit','stable'))
                tick,label = motor.cam.measurement(t[mode])
                assert tick==r['tick'] and (r['margin'] is None or r['margin']>0)
                np.testing.assert_array_equal(label,r['label'])
                for m in streams:
                    m.update(f,x,label,t[mode][:tick+1])
                rows.append(dict(r,n=n,mode=mode,sign=sign))
    regular,muted = [stats([r for r in rows if r['mode']==k]) for k in ('regular','muted')]
    ok = (sum(r['sides'][1]!=0 and r['sides'][0]==0 for r in opening)>=2
          and regular['separate']['legal']>=regular['actual']['legal']-2
          and muted['separate']['legal']>=.9*muted['actual']['legal']
          and all(a>b for a,b in zip(muted['separate']['groups'],muted['reset']['groups'],strict=True)))
    ids = {r['launch'] for r in opening}|{15198}
    reduced = {k:stats([r for r in rows if r['mode']==k and r['launch'] not in ids]) for k in ('regular','muted')}
    return dict(excluding_scores_only=reduced,cpu=cpu,opening=opening,regular=regular,muted=muted,passed=ok,
                common=sorted(launches&ids),
                branches=sum(r['branches'] for r in rows),write_us=max(r['ns'] for r in rows)/1000,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'],d['common'],d['branches'],d['write_us'])
    for k in ('regular','muted'):
        print(k,d[k])
