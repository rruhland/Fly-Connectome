"""CL192. Attribute losses on fixed native arrivals to choice or absent movements."""
from pathlib import Path
from time import process_time
import numpy as np
from . import drive_trials_score as loader,lift_drive as motor,reuse_score as prior
from .reuse_trial import ROOT as OLD,LEAD,skill,digest,_read,_write

ROOT = Path('artifacts/cl192_choice_limits')


def attribute(ix,options,mixed,same,launch):
    possible = options.any(1)
    late = (options&same).any(1)
    absent = ~possible&~mixed
    earlier = possible&~late&~mixed
    after = late&~mixed
    assert np.array_equal(mixed.astype(int)+earlier+after+absent,np.ones(len(ix)))
    return dict(n=len(ix),launches=len(set(launch)),mixed=int(mixed.sum()),
                absent=ix[absent].tolist(),preparation=ix[earlier].tolist(),strike=ix[after].tolist(),
                failure=int((~options).sum()),failure_with_win=int((~options&possible[:,None]).sum()),
                win=int(options.sum()),win_with_failure=int((options&(~options).any(1)[:,None]).sum()))


def verify_reuse(d,b,files):
    src = OLD/'results.json'
    result = _read(src)
    assert all(digest(k)==v for k,v in result['pins'].items())
    assert prior.report()==result
    files.update([src,OLD/'responses.npz'])
    with np.load(OLD/'responses.npz') as z:
        ix = z['index'][2:]
        out = z['survived'][2:,:,[4,0,8]]
        np.testing.assert_allclose(z['u'][2:,-1],b['u'][ix,0],rtol=0.,atol=1.e-10)
        np.testing.assert_array_equal(out[:,-1,0],b['outcome'][ix,0,0])
        # Endpoints are conditional on nominal success in CL191.
        np.testing.assert_array_equal(out[:,-1].all(1),b['outcome'][ix,0].all(1))
    assert ix.tolist()==sum([p['index'] for p in result['panels']],[])
    act = np.array(sum([p['policies']['frozen']['choices'] for p in result['panels']],[]))
    return ix,out,act


def report():
    d,b,_,files = loader.load(motor)
    files.update([Path(__file__),Path(skill.__file__),Path(prior.__file__),ROOT/'PROTOCOL.md'])
    ix,out,act = verify_reuse(d,b,files)
    start = process_time()
    a = np.concatenate([b['outcome'],d['outcome'][:,1:3]],1)
    commands = np.concatenate([b['u'],d['u'][:,1:3]],1)
    same = np.max(abs(commands[:,:,:LEAD]-d['u'][:,None,-1,:LEAD]),axis=(2,3))<=1.e-10
    wide = np.array([abs(skill.width(f))>=.16 and f[1]>=1.18 for f in b['estimate']])
    assert wide[ix].all()
    results = {}
    for role,fn in [('legal',lambda x:x[...,0]),('stable',lambda x:x.all(-1))]:
        options,mixed,reuse = fn(a),fn(d['outcome'][:,-1]),fn(out)
        panels = []
        for k in range(2):
            part = d['panel']==k
            groups = {}
            for name,condition in [('all',part),('wide',part&wide),('other',part&~wide)]:
                use = np.flatnonzero(condition)
                groups[name] = attribute(use,options[use],mixed[use],same[use],d['launch'][use])
            take = np.flatnonzero(part[ix])
            sel = ix[take]
            r = reuse[take]
            first = r[np.arange(len(sel)),act[take]]
            three = r[:,:3].any(1)
            five = r[:,:5].any(1)
            old = options[sel].any(1)
            groups['reuse'] = dict(n=len(sel),frozen=int(first.sum()),three=int(three.sum()),
                    five=int(five.sum()),full=int((five|old).sum()),old=int(old.sum()),
                    mixed=int(mixed[sel].sum()),new=sel[r[:,1:3].any(1)&~old].tolist(),
                    old_only=sel[old&~five].tolist())
            panels.append(groups)
        results[role] = panels
    w = results['legal'][1]['wide']
    choose = len(w['preparation'])+len(w['strike'])>len(w['absent'])
    return dict(results=results,choose=choose,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['choose'],r['cpu'])
    for k,g in r['results'].items():
        for p in g:
            print(k,p['reuse'])
            for name in ('all','wide','other'):
                v = p[name]
                print(name,[len(v[m]) if type(v[m])==list else v[m] for m in
                     ('n','launches','mixed','absent','preparation','strike','failure','failure_with_win','win','win_with_failure')])
