"""CL296. Matched choices and factual feedback through independent setting sequences."""
from pathlib import Path
from time import process_time
from collections import Counter
import numpy as np
from . import associated_changes as learner,drive_surface_score as trial,drive_observer_score as training
from .drive_surface_trials import motor,table,digest,_read,_write

ROOT = Path('artifacts/cl296_associated_changes')
MODES = ('stable','independent','reversed')
ROLES = (*learner.ROLES,'informed')


def blocks(seed,n):
    rng = np.random.default_rng(seed)
    return np.repeat(np.arange(n)%2,rng.integers(1,4,n))[:n]


def schedule(panel,n,mode,phase,opposed):
    surface = blocks(296+panel,n)^phase
    body = (blocks(1296+panel,n)^phase if mode=='independent' else surface.copy())^opposed
    if mode=='reversed':
        body[n//2:] ^= 1
    return (surface+2*body).tolist()


def inputs(files):
    data,limits,_ = trial.load(files)
    experience,_ = training.load(files)
    assert not set(experience['launch'])&{v['launch'] for v in data[0]}
    models = training.fit(experience)['full']
    player = motor.Motor(False)
    L = np.asarray(limits)
    from scripts.experimental import tt1065_rotary_transfer as kine
    files.update((kine.MODEL,Path(kine.__file__)))
    arm = kine.Arm()
    for r in data[0]:
        paths,_,_ = learner.readout.options(player,arm,r['h'])
        sent = learner.readout.commands(paths,np.asarray(r['h']['ref']),L)
        np.testing.assert_allclose(sent[:,0,:6],r['u'],rtol=0.,atol=1.e-10)
    for rows in data:
        q = np.stack([r['q'] for r in rows])[:,:2].reshape(-1,7,5)
        u = np.stack([r['u'] for r in rows])[:,:2].reshape(-1,6,5)
        ref = np.repeat(np.array([r['h']['ref'][:5] for r in rows]),2,axis=0)
        for kind,m in [('learned',models),('simple',None)]:
            z = learner.drive(m,q,ref,u,L).reshape(len(rows),2)
            for j,r in enumerate(rows):
                r[kind] = z[j].tolist()
        for r in rows:
            f,d = table.forecast(player,r['h'])
            r['optical'] = learner.optical(f,d,np.array(r['measurement']))
    return data


def episode(data,panel,mode,phase,opposed):
    ids = [j for j,r in enumerate(data[0]) if r['panel']==panel]
    settings = schedule(panel,len(ids),mode,phase,opposed)
    agents = {k:learner.Memory(k) for k in learner.ROLES}
    records = []
    for i,(j,s) in enumerate(zip(ids,settings,strict=True)):
        r = data[s][j]
        entries = {}
        for k in ROLES:
            if k=='informed':
                a,b,body = s%2,s,s//2
                weight = None
            else:
                m = agents[k]
                a = m.early()
                body = r['simple' if k=='cold' else 'learned'][a]
                weight = float(m.weight[1])
                b = m.late(body)
            award = r['award'][a][b]
            if k!='informed':
                m.write(body,r['optical'],award[0])
            entries[k] = dict(a=a,b=b,body=body,won=award[0],stable=all(award),weight=weight)
        records.append(dict(panel=panel,mode=mode,phase=phase,opposed=opposed,i=i,launch=r['launch'],
                 setting=s,change=i>0 and settings[i-1]!=s,
                 revisit=i>0 and settings[i-1]!=s and s in settings[:i],label=r['optical'],entries=entries))
    return records


def summary(rows):
    scores = {}
    for k in ROLES:
        net = Counter()
        count = Counter()
        for r in rows:
            v = r['entries'][k]
            diff = int(r['entries']['online']['won'])-int(v['won'])
            net[r['launch']] += diff
            count.update(legal=int(v['won']),stable=int(v['stable']),saved=int(diff>0),lost=int(diff<0),
                     first=int(v['won'] and r['change']),revisit=int(v['won'] and r['revisit']),
                     early=int(v['won'] and r['i']<5),body=int(v['body']==r['setting']//2),
                     surface=int(v['b']%2==r['setting']%2))
        scores[k] = dict(count,margin=sum(net.values())-max(0,max(net.values())))
    return dict(n=len(rows),changes=sum(r['change'] for r in rows),revisits=sum(r['revisit'] for r in rows),
                optical=sum(r['label']==r['setting']%2 for r in rows),scores=scores)


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK}
    files.update(Path(v.__file__) for v in (trial,training,training.skill,training.skill.dynamics,
            learner,learner.readout,learner.readout.timing,motor,motor.cam,motor.path,table,table.control,table.prior))
    data = inputs(files)
    scores = {}
    for mode in MODES:
        rows = [r for p in range(3) for phase in (0,1) for opposed in (0,1)
                for r in episode(data,p,mode,phase,opposed)]
        groups = [summary([r for r in rows if r['panel']==p]) for p in range(3)]
        scores[mode] = dict(groups=groups,total=summary(rows),records=rows)
    base = scores['stable']['total']['scores']
    passed = all(g['scores']['online']['legal']>g['scores']['previous']['legal']
                 for g in scores['stable']['groups'])
    free = scores['independent']['total']['scores']
    passed &= base['previous']['margin']>0 and free['online']['legal']>=free['previous']['legal']
    both = all(base['online']['legal']>base[k]['legal'] for k in ('wins','faults'))
    return dict(passed=passed,both=both,scores=scores,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['both'],d['cpu'])
    for mode,v in d['scores'].items():
        print(mode,v['total']['optical'],v['total']['changes'],v['total']['revisits'])
        for k,x in v['total']['scores'].items():
            print(k,[g['scores'][k]['legal'] for g in v['groups']],
                  [x[j] for j in ('legal','stable','saved','lost','first','revisit','body','surface','margin')])
