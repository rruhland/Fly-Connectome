"""CL1002. Select first commands without seeing the current motor response."""
from pathlib import Path
from time import process_time

import numpy as np

from . import early_phase as run, encoder_phase as phase
from .early_phase import ROOT, load, digest, worker


def choose(game,signals,role):
    """The action is committed before the response to this stroke is read."""
    p = np.full(4,.25)
    choices = []
    for i,g in enumerate(game):
        if role=='reset' and i and game[i-1]!=g:
            p.fill(.25)
        pick = int(np.argmax(p))
        choices.append(pick)
        prior = np.full(4,.25) if role=='last' else .8*p+.05
        p = prior*signals[i,pick]
        p /= p.sum()
    return choices


def evidence(rows,base,fit):
    # Compute a separate receipt for each possible action. Only the selected
    # action's receipt enters a trajectory, regardless of legal or failed shot.
    u,ref = [],[]
    for i,r in enumerate(rows):
        b = base[i//4]
        assert (r['id'],r['leg'],r['body'])==(b['id'],b['leg'],i%4)
        np.testing.assert_array_equal(r['q'][0],b['q'][i%4])
        tape = np.array(b['tape'])
        for shift in range(4):
            u.append(run.advance(tape,shift,r['clock'])[:6])
            ref.append(b['ref'])
    q = phase.policy.motion.encoder(np.array([r['q'] for r in rows]).reshape(-1,7,5))
    template = (phase.design(q[:,0],np.array(ref),np.array(u))@fit).reshape(-1,6,5)
    return phase.likelihood(q,template).reshape(-1,4,4,4)


def read(files):
    parts = [load(ROOT/f'case-{i}.json.gz',files) for i in range(4)]
    rows = sorted([r for d in parts for r in d['rows']],key=lambda r:(r['game'],r['leg'],r['body']))
    base = sorted([r for i in range(4) for r in load(phase.ROOT/f'case-{i}.json.gz',files)['rows']],
                  key=lambda r:(r['game'],r['leg']))
    practice = [r for i in range(4) for r in load(phase.earlier.ROOT/f'case-{i}.json.gz',files)['rows']]
    assert len(rows)==732 and len(base)==183 and len(practice)==137
    assert not {r['id'] for r in base}&{r['id'] for r in practice}
    fit = phase.train(sorted(practice,key=lambda r:(r['game'],r['leg'])))
    signals = evidence(rows,base,fit)
    old = load(phase.ROOT/'results.json',files)
    np.testing.assert_array_equal(signals[:,:,0].argmax(2),old['switch']['choices']['prefix'])
    return rows,signals,old,sum(d['cpu'] for d in parts)


def grade(rows,signals,previous,switch):
    games = np.array([r['game'] for r in rows[::4]])
    i = np.arange(len(games))
    lag = np.array([v[1] for v in run.practice.BODIES])
    picks = {}
    for k in ('carry','last','reset'):
        out = np.full((len(i),4),-1)
        for rotation in range(4):
            body = (rotation+(games//4 if switch else 0*games))%4
            out[i,body] = choose(games,signals[i,body],k)
        assert out.min()>=0
        picks[k] = out
    for j in range(4):
        picks[f'lead{j}'] = np.full_like(out,j)
    picks['supplied'] = np.broadcast_to(lag,out.shape)
    for k in ('prefix','carry'):
        late = np.array(previous['choices'][k])
        picks['late_'+k] = np.where(late>0,late+3,0)
    y = np.array([r['wins'] for r in rows])
    assert int(y[::4,0,0].sum())==159
    ix = np.arange(len(y))
    baseline = y[:,0,0]
    own = y[ix,picks['carry'].ravel(),0]
    first = np.r_[True,np.diff(games)!=0]
    change = first & (games%4==0) & (games>0)
    stats = {}
    for k,a in picks.items():
        act = a.ravel()
        won = y[ix,act,0]
        stable = y[ix,act].all(1)
        delta = own.astype(int)-won
        counted = won.reshape(-1,4)
        lead = np.where(a>3,a-3,a)
        motion = {f:float(np.mean([r[f][j] for r,j in zip(rows,act,strict=True)]))
                  for f in ('turns','ratio','peak','variation')}
        stats[k] = dict(legal=int(won.sum()),stable=int(stable.sum()),exact=int((lead==lag).sum()),
            by_body=counted.sum(0).tolist(),stock_loss=int(sum((baseline & ~won)[::4])),
            saved=int((own & ~won).sum()),lost=int((won & ~own).sum()),
            trim=int(delta.sum()-max(np.bincount(games,weights=delta.reshape(-1,4).sum(1)))),
            openings=int(counted[first].sum()),switches=int(counted[change].sum()),
            after_switch_wrong=int((lead[change]!=lag).sum()),revisit=int(counted[games>=16].sum()),
            first_visit=int(counted[games<16].sum()),**motion)
    a,b = stats['carry'],stats['lead0']
    checks = {k:a['legal']>=stats[k]['legal']+2 and a['stable']>=stats[k]['stable'] and stats[k]['trim']>0
              for k in ('reset','late_prefix','last')}
    checks.update(constant=a['legal']>max(stats['lead'+str(j)]['legal'] for j in range(4)),
                  stock=a['stock_loss']<=1,
                  motion=all(a[f]<=1.1*b[f] for f in ('ratio','turns','variation')))
    return dict(stats=stats,checks=checks,choices={k:a.tolist() for k,a in picks.items()})


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[Path(m.__file__) for m in
             (run,phase,phase.policy.motion,phase.earlier,run.practice,run.job)]}
    rows,signals,prior,cpu = read(files)
    old = load(run.prior.ROOT/'results.json',files)
    result = {}
    for key in ('switch','separate'):
        result[key] = d = grade(rows,signals,prior[key],key=='switch')
        print(key,d['checks'])
        for k,v in d['stats'].items():
            if k.startswith('late_'):
                ref = old[key]['stats'][k[5:]]
                assert all(v[f]==ref[f] for f in ('legal','stable','by_body'))
            print(k,v['legal'],v['stable'],v['by_body'],v['exact'],v['saved'],v['lost'],
                  round(v['turns'],3),round(v['ratio'],2),round(v['variation'],3))
    worker._write(ROOT/'results.json',dict(**result,cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    main()
