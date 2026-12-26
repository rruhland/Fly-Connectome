"""CL1615. Carry the last complete movement, with and without current updates."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import transfer_filter as trial
from .transfer_filter import motor, run, src, ref, law, fork, STEP, audit

ROOT = Path('artifacts/cl1615_recent_motion')
NOW = ('broad','recent','reset','generic')
DELAYED = ('snapshot','latest','first','fixed')
MODES = NOW+DELAYED


def advance(play,e,p,x,state,base,allow_first):
    i = MODES.index('reset')
    state[i] = base[i]
    before = state.copy()
    outcomes = []
    for sl,role in [(slice(len(NOW)),'carry'),(slice(len(NOW),None),'fixed')]:
        outcomes.append(play(p,e,np.repeat(x[None],len(state[sl]),axis=0),state[sl],learning=role))
    tape,q = map(np.concatenate,zip(*outcomes))
    start = e['r']['start']
    assert np.array_equal(state[len(NOW):],before[len(NOW):])
    if start is None:
        np.testing.assert_array_equal(state,before)
        return tape
    for j,m in enumerate(MODES):
        enc = STEP*np.floor(q[j,start:]/STEP+.5)
        du = np.diff(tape[j,start-1:,1:4],axis=0)*STEP
        if m in NOW:
            expected,_ = trial.observe(before[j],enc,du)
            np.testing.assert_allclose(state[j],expected,atol=1.e-8,rtol=0)
        if m in ('latest','recent'):
            state[j],_ = trial.observe(base[j],enc,du)
        if m=='snapshot' or m=='first' and allow_first:
            state[j],_ = trial.observe(before[j],enc,du)
    return tape


def episode(play,sim,history,model,arm,role,w,prior,old):
    bank = prior.copy()
    events = []
    fresh = True
    for e,check in zip(history,old['events'],strict=True):
        r = e['r']
        assert (r['seed'],r['offer'])==(check['seed'],check['offer'])
        p = trial.response(r['params'],model,arm)
        x = e['x'] if role=='capped' else motor.values(e,w[None])[0]
        a = advance(play,e,p,x,bank,prior,fresh)
        scores = run.fit.prev.count(sim(p,a,e['setup']),e['deadline'])
        start = r['start']
        for mode in ('broad','generic','fixed','reset'):
            i,j = MODES.index(mode),trial.MODES.index(mode)
            np.testing.assert_array_equal(a[i,:,1:4],check['tape'][j])
            assert scores[i]==check['scores'][j]
        if fresh:
            for key in ('recent','reset'):
                np.testing.assert_array_equal(a[0],a[MODES.index(key)])
            for key in ('latest','first','fixed'):
                np.testing.assert_array_equal(a[len(NOW)],a[MODES.index(key)])
        if start is not None:
            fresh = False
        motion = [None if start is None else audit.motion(p,u,start,e['stop']) for u in a]
        events.append(dict(seed=r['seed'],offer=r['offer'],start=start,
                      scores=scores.tolist(),motion=motion,tape=a[:,:,1:4].astype(int).tolist()))
    return dict(arm=arm,player=role,group=r['group'],panel=e['panel'],events=events)


def comparison(rows):
    out = {}
    n = np.array([[e['scores'] for e in z['events']] for z in rows])
    active = [e['motion'] for z in rows for e in z['events'] if e['start'] is not None]
    for i,m in enumerate(MODES):
        v = n[:,:,i]
        d = n[:,:,0]-v
        out[m] = dict(hits=int(v.sum()),first=int(v[:,0].sum()),later=int(v[:,1:].sum()),
             reaches=[int((v>=k).sum()) for k in (1,2,3,4)],
             gained_by_broad=int(d.clip(min=0).sum()),lost_by_broad=int(-d.clip(max=0).sum()),
             groups=[int(sum(x.sum() for x,z in zip(v,rows) if z['group']==g)) for g in range(4)],
             rapid=sum(a[i]['measured']['rapid'] for a in active),tail=max(a[i]['hold_deg'] for a in active))
    return out


def main():
    archive = trial.ROOT/'results.json.gz'
    original = json.loads(gzip.decompress(archive.read_bytes()))
    files = [Path(k) for k in original['pins'] if ':' not in k]
    assert all(h==original['pins'][k] for k,h in src.pins(files).items())
    files += [archive,Path(__file__),ROOT/'PROTOCOL.md']
    base,_,model,digest = trial.initial(files)
    prior = np.stack([base[trial.MODES.index('generic' if m=='generic' else 'broad')] for m in MODES])
    w = np.array(json.loads((motor.ROOT/'fit.json').read_bytes())['w'])
    stored = iter(original['rows'])
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for history in motor.histories(files,True):
            for arm in trial.ARMS:
                for player in trial.PLAYERS:
                    old = next(stored)
                    assert (old['arm'],old['player'])==(arm,player)
                    rows.append(episode(play,sim,history,model,arm,player,w,prior,old))
            print(len(rows),ref.job.cpu(),flush=True)
    assert next(stored,None) is None
    stats = {}
    for player in trial.PLAYERS:
        subset = [r for r in rows if r['player']==player]
        stats[player] = {}
        for arm in (*trial.ARMS,'all'):
            table = comparison([r for r in subset if arm=='all' or r['arm']==arm])
            stats[player][arm] = table
            print(player,arm,[(a['hits'],a['reaches'][1]) for a in table.values()])
    pins = src.pins(files)
    pins[trial.brake.response.logs.SOURCE] = digest
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=pins,stats=stats,rows=rows,
                          cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
