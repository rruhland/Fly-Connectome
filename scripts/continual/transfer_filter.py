"""CL1614. Disentangle a transferred response and its update covariance."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import feedback_practice as motor, body_diversity as training, response_shape as shape
from .feedback_practice import run, src, ref, law, fork
from .drive_loop import STEP, audit, brake

ROOT = Path('artifacts/cl1614_transfer_filter')
ARMS = ('desk','delay','rotate')
MODES = ('broad','fixed','reset','narrow','generic','mean','cov','wrong','assisted','select')
PLAYERS = ('capped','feedback')


def response(p,model,arm):
    q = np.array(p,float)
    a = q[31:58].reshape(3,9)
    gains = a[:,-1].copy()
    w = model/model[:,-1,None]
    if arm=='rotate':
        w = np.roll(w,1,axis=0)
    if arm=='delay':
        w = np.pad(w[:,:-1],((0,0),(1,0)))
    a[:,:-1] = w[:,:-1]*gains[:,None]
    np.testing.assert_array_equal(a[:,-1],gains)
    return q


def observe(state,q,cmd,learn=True):
    model = run.prior.cross_axis.Response(dict(mean=state[:24].tolist(),P=state[24:].reshape(24,24).tolist()),'ordinary')
    taps = np.zeros((3,8))
    errors = []
    for y,d in zip(np.diff(q,axis=0),cmd):
        taps[:,1:] = taps[:,:-1].copy()
        taps[:,0] = d
        errors.append(abs(model.predict(taps)-y))
        if learn:
            model.update(taps,y)
    return np.r_[model.w,model.p.ravel()],np.array(errors)


def initial(files):
    files += [brake.response.PRIOR,shape.ROOT/'results.json']
    prior = json.loads(files[-2].read_bytes())
    target = json.loads(files[-1].read_bytes())
    raw = brake.response.logs.recorded()
    assert sha256(raw.encode()).hexdigest()==target['digest']
    trials = list(brake.response.logs.read(StringIO(raw)))
    assert [int(k) for k,t in trials]==list(range(41,59))
    states = []
    desk = {}
    for role in MODES:
        weights = training.prior(prior,'cold' if role in ('generic','cov') else role)
        cov = training.prior(prior,'cold' if role in ('generic','mean') else 'broad' if role=='cov' else role)
        state = np.r_[weights['mean'],np.ravel(cov['P'])]
        history = [state]
        for j,(_,r) in enumerate(trials):
            _,u,q = map(np.asarray,zip(*r))
            s,y = observe(history[-1],q,np.diff(u,axis=0,prepend=np.zeros((1,3))),role!='fixed')
            history.append(s)
        rows = {}
        for start in (0,10):
            s = history[start]
            a = []
            for k,t in trials[10:]:
                _,u,q = map(np.asarray,zip(*t))
                s,y = observe(s,q,np.diff(u,axis=0,prepend=np.zeros((1,3))),role!='fixed')
                a.append(y)
                if role=='reset':
                    s = history[start]
            rows[start] = [float(np.concatenate([x[:5] for x in a]).mean()),float(np.concatenate(a).mean())]
        # Desk comparison of initial profiles only. Selection is tested in simulation.
        if role not in ('assisted','select'):
            desk[role] = rows
        states.append(history[10] if role=='assisted' else state)
    return np.stack(states),desk,np.array(target['fits']['shape']),target['digest']


def probes(files):
    table = training.source
    files.append(table.RETURN)
    games = json.loads(gzip.decompress(table.RETURN.read_bytes()))['games']
    assert len(games)==8
    X,Y = [],[]
    for i,g in enumerate(games):
        for p in g['points']:
            changes = table.point_rows(p).x[:,:,[0,8]].mean(axis=-1)*table.RATIO
            u = np.rint(changes/STEP)*STEP
            assert np.abs(u).max()<=8*STEP
            x = np.lib.stride_tricks.sliding_window_view(
                np.pad(u,((7,0),(0,0))),8,axis=0)[:,:,::-1]
            q = np.rint(np.cumsum((x*training.responses(i,True)).sum(2),axis=0)/STEP)*STEP
            X.append(x)
            Y.append(np.diff(q,axis=0,prepend=0.))
    return np.concatenate(X),np.concatenate(Y)


def retention(probe,m):
    x,y = probe
    pred = np.einsum('tij,mij->mti',x,m[:,:24].reshape(-1,3,8))
    return abs(pred-y).mean((1,2)).tolist()


def issue(play,e,p,x,bank,base):
    reset = MODES.index('reset')
    bank[reset] = base[reset]
    a = np.repeat(x[None],len(MODES),axis=0)
    fixed = MODES.index('fixed')
    u,q = play(p,e,a,bank)
    frozen = base[fixed:fixed+1].copy()
    uf,qf = play(p,e,a[:1],frozen,learning='fixed')
    u[fixed],q[fixed] = uf[0],qf[0]
    bank[fixed] = frozen[0]
    return u,q


def select(old,bank,pitches,q,start):
    # Select the next starting estimate on observed movement only.
    j = MODES.index('select')
    cmd = np.diff(pitches[j,start-1:,1:4],axis=0)*STEP
    measurement = STEP*np.floor(q[j,start:]/STEP+.5)
    current,err = observe(old[j],measurement,cmd)
    fresh,fresh_err = observe(run.start(1)[0],measurement,cmd)
    np.testing.assert_allclose(current,bank[j],atol=1.e-8,rtol=0)
    loss = np.minimum(err,4*STEP).sum()
    alternative = np.minimum(fresh_err,4*STEP).sum()
    if alternative<loss:
        bank[j] = fresh
    return [float(loss),float(alternative)]


def episode(play,sim,history,model,arm,role,w,initial,probe):
    bank = initial.copy()
    events = []
    for e in history:
        r = e['r']
        p = response(r['params'],model,arm)
        x = e['x'] if role=='capped' else motor.values(e,w[None])[0]
        before = bank.copy()
        a,q = issue(play,e,p,x,bank,initial)
        y = sim(p,a,e['setup'])
        scores = run.fit.prev.count(y,e['deadline'])
        start = r['start']
        selection = None
        if start is not None:
            selection = select(before,bank,a,q,start)
            for u,b in zip(a,q):
                np.testing.assert_allclose(b,audit.archive.measured(p,u)[:-1,1:4],atol=1.e-9,rtol=0)
                assert abs(u).max()<=34 and abs(np.diff(u,axis=0)).max()<=8
                assert abs(u[e['stop']-1,1:4]-u[e['stop']-2,1:4]).max()<=4
        if r['offer']==0:
            for key in ('select','reset'):
                np.testing.assert_array_equal(a[0],a[MODES.index(key)])
        motion = [None if start is None else audit.motion(p,u,start,e['stop']) for u in a]
        events.append(dict(seed=r['seed'],offer=r['offer'],start=start,select=selection,
                     scores=scores.tolist(),motion=motion,tape=a[:,:,1:4].astype(int).tolist()))
    return dict(arm=arm,player=role,group=r['group'],panel=e['panel'],events=events,
                errors=retention(probe,bank))


def summary(rows):
    scores = np.array([[e['scores'] for e in r['events']] for r in rows])
    measured = [e['motion'] for r in rows for e in r['events'] if e['start'] is not None]
    result = {}
    for j,m in enumerate(MODES):
        n = scores[:,:,j]
        delta = n-scores[:,:,0]
        result[m] = dict(hits=int(n.sum()),first=int(n[:,0].sum()),pairs=int((n>=2).sum()),
            gain=int(np.maximum(delta,0).sum()),loss=int(np.maximum(-delta,0).sum()),
            groups=[int(sum(u.sum() for u,r in zip(n,rows) if r['group']==g)) for g in range(4)],
            rapid=sum(a[j]['measured']['rapid'] for a in measured),
            tail=max(a[j]['hold_deg'] for a in measured),retention=float(np.mean([r['errors'][j] for r in rows])))
    return result


def main():
    path = motor.ROOT/'fit.json'
    saved = json.loads(path.read_bytes())
    files = [Path(k) for k in saved['pins']]
    assert src.pins(files)==saved['pins']
    files += [path,Path(__file__),ROOT/'PROTOCOL.md',*(Path(m.__file__) for m in
                       (training,training.source,shape,run.prior.cross_axis,brake.response.logs))]
    base,desk,model,digest = initial(files)
    probe = probes(files)
    w = np.array(saved['w'])
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for history in motor.histories(files,True):
            for arm in ARMS:
                for role in PLAYERS:
                    rows.append(episode(play,sim,history,model,arm,role,w,base,probe))
            print(len(rows),ref.job.cpu(),flush=True)
    stats = {}
    for role in PLAYERS:
        stats[role] = {}
        for arm in ARMS:
            t = summary([r for r in rows if r['arm']==arm and r['player']==role])
            stats[role][arm] = t
            print(arm,role,[t[m]['hits'] for m in MODES])
    pins = src.pins(files)
    pins[brake.response.logs.SOURCE] = digest
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=pins,stats=stats,desk=desk,rows=rows,
               initial=retention(probe,base),n=len(probe[0]),cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
