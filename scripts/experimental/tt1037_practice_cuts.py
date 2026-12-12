"""Reuse historical TT957 original movements at onset and control six in the practice scorer."""
from pathlib import Path
from time import process_time
import sys
import mujoco
import numpy as np

from . import tt1035_teacher_feedback as T
from .tt4_transfer_trial import _read, _write, _hash

F, H = T.F, T.H
D = H.H
ROOT = Path('artifacts/tt1037_practice_cuts')
PLAN = ROOT/'protocol.json'
REF = ROOT/'referee.npz'
OBS = ROOT/'public.npz'
CUTS = (0,6)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(D.B.PLAN)
    files = [Path(__file__),Path(T.__file__),D.PLAN,D.B.PLAN,D.B.ROOT/'observations.json.gz',T.PLAN,F.PLAN]
    files += [Path(f) for f in p['cases'][72:96]]
    readings = iter(_read(D.B.ROOT/'observations.json.gz')['practice'])
    cut = _read(D.PLAN)['cutoff']
    jobs = []
    held = {_read(Path(b['f']))['points'][b['j']]['card']['id'] for b in _read(F.PLAN)['jobs']}
    for f in p['cases'][72:96]:
        for j,pt in enumerate(_read(Path(f))['points']):
            assert pt['card']['id'] not in held
            cases = []
            for k,credit in enumerate(pt['credit']):
                r = next(readings)
                assert (r['launch'],r['leg'],r['paid'])==(pt['card']['id'],k,credit['legal'])
                if r['6-6']>cut:
                    cases.append(k)
            if cases:
                jobs.append(dict(file=f,point=j,legs=cases))
    assert next(readings,None) is None and sum(len(b['legs']) for b in jobs)==45
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        jobs=jobs,method='TT957 prior 45 unfamiliar +6 histories, disjoint from TT969. Capture '
        'all cuts in one physical partner replay per point, and check reproduction '
        'of original awards from both control zero and control six. Public packet '
        'history and original drives stored separately from integration snapshots. '
        'The historical complete drives are for training only. The +6 novelty test '
        'is unavailable at control zero. Require at least 43/45 label matches per cut.'))


def restore(a,i,r,public,ref):
    mujoco.mj_setState(a.model,a.data,ref['state'][i,r],F.SPEC)
    a._received_bounce = bool(ref['bounce'][i,r])
    x = public['observations'][i]
    j = CUTS[r]+1
    args = (public['gain'],x[j,6:12],x[j-1,6:12],x[j,12:],public['stride'])
    np.testing.assert_array_equal(a.joints,args[1])
    return args


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    start = process_time()
    a = F.referee()
    with np.load(F.TEST) as data:
        gain,stride = data['gain'],data['stride']
    states,flags,ctx,commands,paid,ids = [],[],[],[],[],[]
    for i,job in enumerate(p['jobs']):
        pt = _read(Path(job['file']))['points'][job['point']]
        with H.U.Y.course(a),H.S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            t = 0
            for k in job['legs']:
                w = pt['windows'][k]
                saved,bounce = [],[]
                for cut in CUTS:
                    while t<w['t']+cut:
                        end,cap,_ = H.A.O.advance(a,np.array(pt['actions'][t]))
                        assert not end and not cap
                        t += 1
                    np.testing.assert_array_equal(a.joints,w['ticks'][cut]['q'])
                    state = np.empty(mujoco.mj_stateSize(a.model,F.SPEC))
                    mujoco.mj_getState(a.model,a.data,state,F.SPEC)
                    saved.append(state)
                    bounce.append(a._received_bounce)
                h = w['pre'][-1:]+w['ticks']
                seq = np.array([np.r_[v['x'] if v['x'] is not None else np.full(6,np.nan),v['q'],v['ref']]
                                for v in h[:10]])
                assert seq.shape==(10,18)
                ctx.append(seq)
                d = np.zeros((38,5))
                for j,r in enumerate(w['ticks'][:38]):
                    d[j] = pt['actions'][w['t']+j][:5]+gain@H.U.Body.body(r['q'],h[j]['q'],r['ref'])
                commands.append(d)
                states.append(saved)
                flags.append(bounce)
                paid.append(pt['credit'][k]['legal'])
                ids.append(pt['card']['id'])
            print(i,len(ids),round(process_time()-start,1),flush=True)
    public = dict(observations=np.array(ctx),gain=gain,stride=stride,launch=np.array(ids))
    ref = dict(state=np.array(states),bounce=np.array(flags),prior=np.array(commands),legal=np.array(paid))
    np.savez_compressed(OBS,**public)
    np.savez_compressed(REF,**ref)
    checks = []
    with H.U.Y.course(a),H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(a,1)
        for r,cut in enumerate(CUTS):
            awards = []
            for i,d in enumerate(commands):
                args = restore(a,i,r,public,ref)
                z = T.measure(sim,args,d[None,cut:cut+32])
                awards.append(bool(z['legal'][0]))
            checks.append([i for i,(y,l) in enumerate(zip(awards,paid)) if y!=l])
    s = dict(protocol=_hash(PLAN),training=_hash(REF),public=_hash(OBS),differences=checks,
             native=sum(paid),advance=max(map(len,checks))<=2,cpu=process_time()-start)
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()
