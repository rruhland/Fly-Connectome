"""Public joint trajectories and an isolated, evaluator-only historical practice fixture."""
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import sys

import mujoco
import numpy as np

from . import tt991_novel_transfer as H
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1005_stroke_observations')
PLAN = ROOT/'protocol.json'
TRAIN = ROOT/'successes.npz'
TEST = ROOT/'approaches.npz'
# These opaque replay snapshots are only for the historical practice scorer.
FIXTURE = ROOT/'referee.npz'
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
N = 32
CUT = 6


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    cases = _read(H.H.B.PLAN)['cases']
    lessons = []
    for source, name, start in [(820,'example',0),(875,'example',0),(922,'lesson',0),(990,'lesson',6)]:
        paths = sorted(ROOT.parent.glob(f'tt{source}_*/{name}-*.json.gz'))
        assert paths
        lessons.extend(dict(f=str(f),start=start) for f in paths)
    files = [Path(__file__),H.PLAN,H.H.B.PLAN,Path(H.__file__),Path(H.C.__file__),
             *map(Path,cases),*(Path(z['f']) for z in lessons)]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(jobs=p['jobs'],experience=cases[:96],lessons=lessons,pins=pins,
        method='Historical TT991 unusual cases on TT969. Keep the earlier TT905, '
            'TT919, TT934 and TT957 legal trajectories, and legal coach examples '
            'from TT820, TT875, TT922, TT990. Public camera, encoder, reference '
            'and command only in the demonstration matrix. Split test features '
            'at +6 and store original continuation and replay snapshot separately '
            'for use by the scorer only. Audit the replayed original against all '
            '53 native awards. No online claim.',
        gate='Require >=51/53 agreement of the original with the isolated practice referee.'))


def record(history, commands, start, gain):
    # Keep six controls before the decision so the swing can be slowed.
    seq = history[start-1:start+N+CUT]
    n = min(len(seq)-1,len(commands))
    assert n>CUT
    q = np.array([v['q'][:5] for v in seq[:n+1]])
    r = np.array([v['ref'][:5] for v in seq[1:n+1]])
    body = np.column_stack((q[1:],np.diff(q,axis=0),r-q[1:]))
    u = np.array(commands[:n])[:,:5]
    d = u + body@gain.T
    x = np.array([v['x'] if v['x'] is not None else np.full(6,np.nan) for v in seq[1:n+1]])
    def pad(z):
        return np.pad(z,((0,CUT+N-n),(0,0)),mode='edge')
    return np.column_stack((pad(x),pad(body),pad(u),pad(d))),n


def training(p,m,held):
    records, ids, length = [],[],[]
    for f in p['experience']:
        for pt in _read(Path(f))['points']:
            assert pt['card']['id'] not in held
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                if c['legal']:
                    v,n = record(w['pre']+w['ticks'],pt['actions'][w['t']:],len(w['pre']),m.actor.gain)
                    records.append(v)
                    ids.append(pt['card']['id'])
                    length.append(n)
    ordinary = len(records)
    for z in p['lessons']:
        demo = _read(Path(z['f']))
        if not demo['replay']['legal']:
            continue
        c = demo['case']
        game = _read(Path(c['origin']))
        pt = game['point'] if 'point' in game else game['points'][c['point']]
        assert pt['card']['id'] not in held
        begin = demo['onset']-z['start']
        h = demo['history']
        cmd = pt['actions'][begin:demo['onset']]+demo['tape']
        v,n = record(h,cmd,14-z['start'],m.actor.gain)
        records.append(v)
        ids.append(pt['card']['id'])
        length.append(n)
    a = np.array(records)
    assert np.isfinite(a[:,CUT]).all()
    np.savez_compressed(TRAIN,rows=a,n=length,launch=ids,gain=m.actor.gain,stride=m.limits[0])
    return [ordinary,len(records)-ordinary]


def referee():
    H.C.compiled()
    H.S.C.worker([1])
    a = H.S.M.WORLD[0][0]
    a.max_steps = 1000000
    return a


def prepare(p,m):
    a = referee()
    ctx, states, flags, original, paid, labels = [],[],[],[],[],[]
    for i,b in enumerate(p['jobs']):
        pt = _read(Path(b['f']))['points'][b['j']]
        with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            t = 0
            for c in b['cases']:
                w = pt['windows'][c['k']]
                tick = w['t']+CUT
                while t<tick:
                    end,cap,_ = H.A.O.advance(a,np.asarray(pt['actions'][t]))
                    assert not end and not cap
                    t += 1
                base,args = H.original(m,pt,c['k'])
                assert np.array_equal(a.joints,args[1])
                assert c['key']==H.project(w).tolist()
                state = np.empty(mujoco.mj_stateSize(a.model,SPEC))
                mujoco.mj_getState(a.model,a.data,state,SPEC)
                states.append(state)
                flags.append(a._received_bounce)
                original.append(base)
                paid.append(c['paid'])
                labels.append(pt['card']['id'])
                prefix = [np.r_[v['x'] if v['x'] is not None else np.full(6,np.nan),v['q'],v['ref']]
                          for v in w['ticks'][:CUT+1]]
                ctx.append(prefix)
            print('point',i,'cases',len(paid),round(process_time(),1),flush=True)
    np.savez_compressed(TEST,public=ctx,gain=m.actor.gain,stride=m.limits[0])
    np.savez_compressed(FIXTURE,opaque=states,received=flags,prior=original,legal=paid)
    return a,set(labels)


def evaluate(drives,a=None):
    """Referee. Accept fully materialized commands before touching any fixture."""
    assert drives.shape[0]==53 and drives.shape[2:]==(N,5) and np.isfinite(drives).all()
    if a is None:
        a = referee()
    with np.load(TEST) as f:
        q = f['public'][:,-1,6:12]
        prev = f['public'][:,-2,6:12]
        ref = f['public'][:,-1,12:]
        stride,gain = f['stride'],f['gain']
    with np.load(FIXTURE) as f:
        logged = f['legal']
        states,flags,prior = f['opaque'],f['received'],f['prior']
    scores = []
    with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
        env = SimpleNamespace(engine=SimpleNamespace(predict=H.A.L.F.native.Rollout(a,1)))
        for i,row in enumerate(drives):
            mujoco.mj_setState(a.model,a.data,states[i],SPEC)
            a._received_bounce = bool(flags[i])
            assert np.array_equal(a.joints,q[i])
            args = (gain,q[i],prev[i],ref[i],stride)
            legal = H.C.teacher(env,np.concatenate([prior[i,None],row]),args)[0]
            scores.append(legal)
    return np.array(scores),logged


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    m = H.U.Y.motor('early')
    a,held = prepare(p,m)
    y,paid = evaluate(np.zeros((53,0,N,5)),a)
    agree = int(np.sum(y[:,0]==paid))
    print('agreement',agree,flush=True)
    examples = training(p,m,held)
    s = dict(agreement=agree,examples=examples,advance=agree>=51,cpu=process_time()-start,
             protocol=_hash(PLAN),files={f.name:_hash(f) for f in (TEST,TRAIN,FIXTURE)})
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    globals()[sys.argv[1]]()
