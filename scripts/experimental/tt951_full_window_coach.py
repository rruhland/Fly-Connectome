"""Whole-stroke feedback teaching with a longer time window and no candidate search at deployment."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt950_whole_stroke as T,tt916_contact_objective as C
from .tt4_transfer_trial import _read,_write,_hash

B,A,L,S = T.B,T.A,T.L,T.S
ROOT = Path('artifacts/tt951_full_window_coach')
PLAN = ROOT/'protocol.json'
N = 32


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert not s['advance']
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',Path(C.__file__)]
    audit = []
    for i,b in enumerate(p['jobs']):
        f = T.path(i)
        assert s['files'][i]==_hash(f)
        files.append(f)
        for c,r in zip(b['cases'],_read(f)['rows'],strict=True):
            if r['paid']==r['anchor']:
                continue
            pt = A.episode(b['job'])
            w = pt['windows'][c['k']]
            t = w['t']
            hit = pt['placements']['delivered'][c['k']]['near_contact']['step']-t
            award = pt['credit'][c['k']]['t']-t+1
            audit.append([r['idx'],hit,award])
            assert hit>21 or award>80
    assert len(audit)==2
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(seed=951121226,overrun=audit,
        method='TT950 had two reference mismatches, both beyond the old '
        'horizon. Give the training environment 32 near controls and '
        '120 to award. Check all 29 references. Separately ask if the '
        'nine hard approaches admit robust whole strokes. Use training '
        'teacher only, signed executed commands and body history for the '
        'initial drive, then four rounds of coordinated variations from '
        'onset. Teacher ranks by legal award then TT916 training loss '
        'on missed attempts. Use a joint distribution over three smooth '
        'basis functions and all five joints, update it from elite '
        'movements. Check each final demonstration with eight small '
        'drive perturbations. Only successful joint demonstrations are '
        'eligible for later reuse. No teacher scores, hidden observations '
        'or simulation in the player. No game credit.',
        gate='Require 29/29 original labels and legal demonstrations on '
        '>=6/9 hard cases with at least four robust to six or more of '
        'eight perturbations. If passed validate with full native '
        'command replay before student training. Otherwise investigate '
        'physical opportunity before this cue.')
    _write(PLAN,p)


@lru_cache(maxsize=1)
def compiled():
    f = L.F
    initial = f.INITIAL.replace('frames * 6 + 60','frames * 6 + 192')
    feedback = f.FEEDBACK.replace('t < 10','t < 32')
    assert initial!=f.INITIAL and feedback!=f.FEEDBACK
    with patch.multiple(f,INITIAL=initial,FEEDBACK=feedback,inject=B.inject):
        return f.compiled.__wrapped__()


def teacher(env,d,args):
    sim = env.engine.predict
    gain,q,prev,ref,stride = args
    n = len(d)
    params = np.r_[q[:5],prev[:5],ref[:5],stride[:5],gain.ravel()]
    buf = np.zeros((n,120,6))
    buf[:,:N,:5] = d
    buf.reshape(n,-1)[:,6*N:6*N+len(params)] = params
    feedback = np.zeros((n,9))
    with patch.object(sim,'trial',compiled()):
        rates,y = sim.trajectories(buf,L.P.AIM,N*L.P.DT,feedback=feedback)
    loss,legal = C.objective(y,feedback)
    cost = np.where(legal,-1.,loss)
    assert np.isfinite(cost).all()
    return legal,cost,rates[:,:N]


def learn(env,d,args,rng):
    basis = np.zeros((N,3))
    basis[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    center = np.zeros(15)
    cov = .20**2*np.eye(15)
    elite = np.zeros((1,15))
    history = []
    for _ in range(4):
        noise = rng.normal(size=(12,15))@np.linalg.cholesky(cov).T
        z = np.vstack((elite,center+noise,center-noise))
        drives = d+basis@z.reshape(-1,3,5)
        ok,cost,_ = teacher(env,drives,args)
        order = np.argsort(cost+.03*(z*z).sum(1))
        elite = z[order[:6]]
        history.append(dict(coeff=z.tolist(),legal=ok.tolist(),cost=cost.tolist()))
        center = elite.mean(0)
        cov = .4*cov+.6*np.cov(elite.T)+.025**2*np.eye(15)
    w = d+basis@elite[0].reshape(3,5)
    error = rng.normal(size=(4,3,5))*.02
    probes = w+basis@np.concatenate([np.zeros((1,3,5)),error,-error])
    ok,_,rates = teacher(env,probes,args)
    return dict(history=history,legal=bool(ok[0]),repeats=int(sum(ok[1:])),
                drive=w.tolist(),rates=rates[0].tolist())


def path(i):
    return ROOT/f'point-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    def trial(a,env,m,pt,c):
        k = c['k']
        w = pt['windows'][k]
        prev = np.array(w['pre'][-1]['q'])
        q,ref = map(np.array,(w['ticks'][0]['q'],w['ticks'][0]['ref']))
        assert np.array_equal(a.joints,q)
        args = (m.actor.gain,q,prev,ref,m.limits[0])
        d = np.zeros((N,5))
        for j,v in enumerate(w['ticks'][:N]):
            d[j] = np.asarray(pt['actions'][w['t']+j][:5])+m.actor.gain@L.D.F.B.body(v['q'],prev,v['ref'])
            prev = v['q']
        y,_,_ = teacher(env,d[None],args)
        idx = c['idx']
        z = dict(idx=idx,paid=c['paid'],observed=bool(y[0]))
        if idx in p['hard']:
            z['lesson'] = learn(env,d,args,np.random.default_rng(p['seed']+idx))
        return z
    i0 = 0
    for i,b in enumerate(p['jobs']):
        for j,c in enumerate(b['cases']):
            c['idx'] = i0+j
        i0 += len(b['cases'])
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            rows = T.replay(a,b,m,trial)
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        print(i,[(r['idx'],r['paid']==r['observed'],(r.get('lesson') or {}).get('legal'),
               (r.get('lesson') or {}).get('repeats')) for r in z['rows']],flush=True)


def report():
    rows,files,cpu = [],[],0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        rows.extend(z['rows'])
        files.append(_hash(f))
        cpu += z['cpu']
    assert [r['idx'] for r in rows]==list(range(29))
    agree = sum(r['paid']==r['observed'] for r in rows)
    saved = [r['idx'] for r in rows if r.get('lesson',{}).get('legal')]
    robust = [i for i in saved if rows[i]['lesson']['repeats']>=6]
    ok = agree==29 and len(saved)>=6 and len(robust)>=4
    print(agree,saved,robust,cpu,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,agreement=agree,
                                  saved=saved,robust=robust,cpu=cpu,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
