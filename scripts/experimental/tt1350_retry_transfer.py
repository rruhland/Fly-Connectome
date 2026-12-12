"""Does experience shorten acquisition when immediate transfer fails?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1330_left_motion as M, tt1281_pooled_drives as prior
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1350_retry_transfer')
PLAN = ROOT/'protocol.json'
BUDGET = 12
MODES = ['warm','blind','cold','ordinary']
P = M.old


def pools(history):
    """Extract distinct policies and count the different successful practice shots."""
    unique = {}
    for h in history:
        for matrix,y in zip(h['matrices'],np.array(h['legal']).T,strict=True):
            key = np.asarray(matrix).tobytes()
            if key in unique:
                assert np.array_equal(unique[key][1],y)
            else:
                unique[key] = (matrix,y)
    w,y = zip(*unique.values())
    return np.array(w),np.array(y)


def rank(w,y):
    # Repeated rewards on the same shot have diminishing influence. Among
    # similarly useful actions, favor different commands in the next retry.
    flat = w.reshape(len(w),-1)
    scale = np.maximum(np.std(flat,axis=0),1.e-6)
    dist = np.ones(len(w))
    usage = np.zeros(y.shape[1])
    chosen = []
    for _ in range(BUDGET):
        score = (y@(1./(1.+usage))) * (.25+.75*dist)
        score[chosen] = -1.
        i = int(np.argmax(score))
        chosen.append(i)
        usage += y[i]
        gap = np.sqrt(np.mean(((flat-flat[i])/scale)**2,axis=1))
        dist = np.minimum(dist,gap)
    return chosen


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (M,P,M.left,prior,M.scorer)]
    files += [Path(__file__),M.PLAN,M.MODEL,M.HISTORY,M.ROOT/'summary.json',
              P.ROOT/'summary.json',M.left.ROOT/'summary.json',P.DATA,M.left.DATA]
    w,y = pools(_read(M.HISTORY))
    rng = np.random.default_rng(13501212)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        budget=BUDGET,roles=MODES,prior_size=len(w),warm=rank(w,y),
        blind=rng.choice(len(w),BUDGET,replace=False).tolist(),cold=list(range(BUDGET)),
        method='TT1330 single-policy transfer failed. For all eligible nontraining '
        'windows in held TT1303 and TT1280, retry from the same +6 snapshot up '
        'to twelve times. A public optical cue selects the stroke parameters '
        'once per attempt. Only public legal award decides whether to keep '
        'trying. Same exact physical arm state and incoming ball for every '
        'retry. Compare ranking by successful prior training outcomes and '
        'diversity against blind draws from same teacher archive, initial '
        'untrained population and same random changes around the TT1281 '
        'ordinary optical drive. Controllers share table tennis experience. '
        'No deployment or real recurrence claim. Keep all evaluation results '
        'out of training. Repeated launch IDs count separately by window and '
        'report distinct IDs. Unsolved costs budget plus one.',
        gate='Warm should recover at least half the eligible cases and save '
        'at least 20 percent mean attempts relative to the strongest control. '
        'Only advance if also a gain on each source separately.'))
    print(len(w),y.sum(1).max())


def record(y):
    hit = np.flatnonzero(y)
    return dict(attempts=int(hit[0])+1 if len(hit) else BUDGET+1,legal=y.tolist())


def summarize(rows):
    n = np.array([[r['tries'][k]['attempts'] for k in MODES] for r in rows])
    return dict(n=len(n),launches=len(set(r['launch'] for r in rows)),
                first=(n==1).sum(0).tolist(),solved=(n<=BUDGET).sum(0).tolist(),
                mean=n.mean(0).tolist())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    params = _read(M.MODEL)['params']
    w,y = pools(_read(M.HISTORY))
    assert p['warm']==rank(w,y)
    bank = np.stack([w[p[k]] for k in MODES[:3]])
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for name,cases in [('held',list(M.left.load(m))[M.TRAIN:]),('transfer',P.load(m))]:
            for r,c in cases:
                sight = M.cue(r['x'])
                if not M.eligible(r['onset'],sight):
                    continue
                assert r['launch'] not in _read(M.PLAN)['train']
                base,features = M.basis(params,sight)
                raw = prior.cue(m,r['onset'],r['x'])[:M.STEPS]
                changes = features@bank
                batch = np.concatenate([base+changes.reshape(-1,M.STEPS,5),raw+changes[2]])
                c.restore(a)
                legal,_,_ = M.practice(sim,c,r['latch'],batch)
                tries = {k:record(q) for k,q in zip(MODES,legal.reshape(4,-1),strict=True)}
                rows.append(dict(group=name,panel=r['panel'],launch=r['launch'],leg=r['k'],
                                 original=r['paid'],tries=tries))
    stats = {g:summarize([r for r in rows if r['group']==g]) for g in ('held','transfer')}
    s = summarize(rows)
    passed = bool(s['solved'][0]*2>=s['n'] and s['mean'][0]<=.8*min(s['mean'][1:])
              and all(h['mean'][0]<min(h['mean'][1:]) for h in stats.values()))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,by_group=stats,overall=s,
        passed=passed,cpu=process_time()-start))
    print(s,stats,passed)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
