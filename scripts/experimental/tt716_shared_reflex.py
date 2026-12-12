"""Optimize one signed joint reflex on sets of approaches with a common movement policy."""
from pathlib import Path
from time import process_time
import os
import sys
from multiprocessing import get_context

import numpy as np
from . import tt715_speed_skill as V
from .tt4_transfer_trial import _read,_write,_hash

P,H,G,M,E = V.P,V.H,V.G,V.M,V.E
ROOT = Path('artifacts/tt716_shared_reflex')
PLAN = ROOT/'protocol.json'
TRAIN = ROOT/'practice.json'
ZERO = np.zeros((3,5))
ROLES = ('drive','prior','cold','warm','reverse')
SEED = 716018


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    fit = V.Q.ROOT/'summary.json'
    assert _read(fit)['stats']['advance']
    files = [Path(__file__),Path(V.__file__),Path(E.__file__),Path(E.F.__file__),E.F.CPP,
             Path(G.__file__),H.PLAN,H.ROOT/'summary.json',P.R.BANK,M.BANK,M.PLAN,M.F.MODEL,
             M.C.S.MODEL,M.C.O.MAP,fit]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='At a forecast offset >=60 mm only, form [1, horizontal signed offset, vertical '
        'signed offset] with distances scaled by 80 mm and clipped at +/-1. Interpret one common '
        '3x5 matrix as adjustments to the five tracked joint angles. Multiply by the learned angle '
        'feedback block and add to every TT655 drive command before live feedback and clipping. '
        'No execution-time search. Fit with paired population changes to the matrix, one reward per '
        'policy averaged over every flagged approach. Nominal TT656 practice only. Give a legal award, '
        'a small additional margin term from modeled consequences, and extra cost to losing a paid '
        'movement. Retain the strongest full-batch incumbent. Three generations on old TT678 (115), '
        'then four on TT708 (32), matched to a cold fit on TT708 with the same noise. Keep TT710 '
        '(41 flagged) for historical comparison. All other commands unchanged by construction. '
        'No inference of online learning from this practice-only study.',
        gate='Continue to transfer if warm or cold gains >=5 net legal on TT708 with <=2 losses. '
        'On TT710 require warm >=5 net gains with <=2 losses, no lost openings, more legal than '
        'reverse, and >=1 opening rescue before paired native confirmation. Separately require warm '
        'to exceed cold on TT708 before updates and after generation one, then match or beat cold '
        'on TT710 to support accelerated acquisition. Report retention on TT678.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def encode(z):
    tangent = G.tangent(z)
    return np.column_stack([np.ones(len(z)),np.clip(tangent[:,[0,2]]/.08,-1.,1.)])


def emit(phi,w,gain):
    # A shift of the tracked equilibrium changes only the absolute angle term.
    angle = np.clip(np.einsum('i,nij->nj',phi,w),-.075,.075)
    return np.clip(angle@gain[:,:5].T,-.4,.4)


def prepare(rows,model):
    s,x,d = [np.stack(a) for a in zip(*(V.readout(model,r['history']) for r in rows))]
    z = V.projection(model,s,x,d)
    keys = encode(z)
    return [(r['history'][:25],dr.reshape(10,5),k,r.get('first',False),r['case']['arrival'])
            for r,dr,k,risk in zip(rows,d,keys,z[:,4]>=.06,strict=True) if risk]


def setup(transfer=False):
    check()
    with np.load(M.BANK) as bank:
        model = M.Model(bank)
    history = _read(H.ROOT/'summary.json')['results']
    data = {}
    for role in (['transfer'] if transfer else ['practice','earlier']):
        if role=='earlier':
            rows = _read(P.R.BANK)['rows']
        else:
            rows,meta = H.collect(role)
            assert meta['files']==history[role]['files']
        data[role] = prepare(rows,model)
        assert len(data[role])==dict(earlier=115,practice=32,transfer=41)[role]
    return data,model.actor.gain,model.limits[0]


def init():
    global grader,scope
    E.F.compiled()
    scope = E.D.E.grade_environment()
    grader = scope.__enter__()


def one(arg):
    row,w,gain,stride = arg
    start = process_time()
    h,d,phi,_,_ = row
    E.D.T.fast.load_state(grader,h,24)
    drives = d[None,:,:]+emit(phi,w,gain)[:,None,:]
    q,prev,ref = np.array(h[-1]['q']),np.array(h[-2]['q']),np.array(h[-1]['ref'])
    z = E.grade(grader,drives,gain,q,prev,ref,stride)
    return z,process_time()-start


class Practice:
    def __init__(self,pool,data,gain,stride):
        self.pool,self.data,self.gain,self.stride = pool,data,gain,stride
        self.cpu,self.calls = 0.,0

    def trial(self,role,w):
        rows = self.data[role]
        runs = self.pool.map(one,[(r,w,self.gain,self.stride) for r in rows],chunksize=2)
        self.cpu += sum(v for _,v in runs)
        self.calls += len(runs)*len(w)
        return np.stack([z for z,_ in runs])


def fitness(z,paid):
    cost,legal,place = z.transpose(2,0,1)
    loss = paid[:,None]*(1.-legal)
    margin = .035*np.clip(place,0.,1.2)-.011*np.clip(cost,0.,15.)
    return (legal-.35*loss+margin).mean(axis=0)


def summary(z,first):
    y = z[:,:,1].astype(bool)
    saves,losses = y&~y[:,:1],~y&y[:,:1]
    return dict(legal=y.sum(0).tolist(),saves=saves.sum(0).tolist(),lost=losses.sum(0).tolist(),
                saved_first=saves[first].sum(0).tolist(),lost_first=losses[first].sum(0).tolist(),
                deep=(z[:,:,2]>=1.).sum(0).tolist())


def learn(env,role,w,iters,seed):
    rng = np.random.default_rng(seed)
    book = []
    initial = env.trial(role,np.stack([ZERO,w]))
    paid = initial[:,0,1]
    print(role,'start',initial[:,:,1].sum(0),flush=True)
    for j in range(iters):
        noise = rng.normal(size=(8,3,5))*(.024*.78**j)
        candidates = np.concatenate([w[None,:,:],w+noise,w-noise])
        z = env.trial(role,candidates)
        value = fitness(z,paid)
        elite = np.argsort(-value,kind='stable')[:4]
        mix = candidates[elite].mean(0)
        pooled = env.trial(role,mix[None,:,:])
        z = np.concatenate([z,pooled],axis=1)
        candidates = np.concatenate([candidates,mix[None,:,:]])
        score = fitness(z,paid)
        choice = int(np.argmax(score))
        w = candidates[choice]
        item = dict(utility=score.tolist(),wins=z[:,:,1].sum(0).tolist(),choice=choice,w=w.tolist())
        book.append(item)
        print(role,j,item['wins'][choice],round(score[choice],3),flush=True)
    return w,dict(start=initial[:,:,1].sum(0).tolist(),trace=book)


def panel(env,role,w):
    z = env.trial(role,w)
    first = np.array([r[3] for r in env.data[role]],bool)
    out = summary(z,first)
    print(role,out,flush=True)
    return dict(stats=out,grades=z.tolist(),arrivals=[r[4] for r in env.data[role]])


def eligible(z,j):
    return z['saves'][j]-z['lost'][j]>=5 and z['lost'][j]<=2


def fit(env):
    prior,p = learn(env,'earlier',ZERO,3,SEED)
    warm,a = learn(env,'practice',prior,4,SEED+1)
    cold,b = learn(env,'practice',ZERO,4,SEED+1)
    w = np.stack([ZERO,prior,cold,warm,-warm])
    practice = panel(env,'practice',w)
    z = practice['stats']
    assert z['legal'][0]==17
    advance = eligible(z,2) or eligible(z,3)
    retention = panel(env,'earlier',w)
    def early(record):
        q = record['trace'][0]
        return q['wins'][q['choice']]
    faster = a['start'][1]>b['start'][1] and early(a)>early(b)
    _write(TRAIN,dict(protocol=_hash(PLAN),earlier=p,warm=a,cold=b,roles=ROLES,w=w.tolist(),
             practice=practice,retention=retention,advance=advance,faster=faster,cpu=env.cpu,calls=env.calls))
    print(advance,faster,env.calls,env.cpu)


def transfer(env):
    p = _read(TRAIN)
    assert p['protocol']==_hash(PLAN) and p['advance']
    panel_out = panel(env,'transfer',np.array(p['w']))
    z = panel_out['stats']
    advance = eligible(z,3) and z['lost_first'][3]==0 and z['saved_first'][3]>=1 and z['legal'][3]>z['legal'][4]
    faster = p['faster'] and z['legal'][3]>=z['legal'][2]
    _write(ROOT/'transfer.json',dict(train=_hash(TRAIN),panel=panel_out,advance=advance,faster=faster,
                                      cpu=env.cpu,calls=env.calls))
    print(advance,faster,env.calls,env.cpu)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        assert cmd in ('fit','transfer')
        s = setup(cmd=='transfer')
        E.F.compiled()
        with get_context('fork').Pool(4,initializer=init) as workers:
            (fit if cmd=='fit' else transfer)(Practice(workers,*s))
