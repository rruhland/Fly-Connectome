"""Can earlier public motion plus physical error feedback accelerate practice?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1474_transfer_credit as B
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1476_rehearsal')
PLAN = ROOT/'protocol.json'
A,P,D,C = B.A,B.P,B.D,B.C
ROLES = ['local','frozen','unrelated','own']
N = 6
ROUNDS = 4


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (B,A,P,P.E,C)]
    files += [Path(__file__),A.BANK,A.PLAN,C.PLAN,C.DATA,C.ROOT/'summary.json',B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,rounds=ROUNDS,n=N,method='On each TT1473 prior fault, up to four '
        'batches of six repeated training attempts. Start local from the TT1453 average '
        'target path and Gaussian variations along the differences of the twelve nearest '
        'public successful paths. After a failed batch move to the best two suggestions '
        'so far, favoring departures near the target and center contact. Keep the same '
        'proposal scale and directions for the frozen mean. Compare doing the same '
        'update with twelve unrelated earlier successes and generic smooth perturbations '
        'of the original attempt. The latter sees the public target history of its '
        'own mistake. Stop at the first batch with legal returns and retain the one with '
        'least teacher loss. Evaluate six small signed rate jitters independently per '
        'local solution. Historical repeated attempts using private teacher contact '
        'and separation feedback only in training. Never use a replay grader in the player.',
        gate='At least 24 of 48 solutions by 24 practice attempts, including 16 '
        'retaining >=5 of 6 jitters. Seek >=4 more solutions than frozen and at '
        'least as many as own and unrelated. Otherwise stop this training recipe.'))


def loss(z):
    v = z['exit']
    aim = (np.array([0.,.68,.78])-v[:,5:8])/.68
    aim[:,2] += 4.905*.68
    miss = np.linalg.norm(v[:,2:5]-aim,axis=1)
    p = z['approach']
    offset = np.linalg.norm(np.cross(p[:,1:4]-p[:,4:7],p[:,7:10]),axis=1)
    return (~z['legal']).astype(float)+np.where(v[:,1]>0,.08*np.minimum(7.,miss)+
             np.minimum(.18,1.5*offset),.78)


def start(t,pt,w,center,bank,rng):
    s = A.side(t['x'])
    paths,idx = A.targets(t,center,bank)
    others = rng.choice(len(bank['x']),len(idx),replace=False)
    blind = A.fold(bank['path'][others],s,center)
    own = np.array([v['ref'][:5] for v in w['ticks'][1:21]])
    if len(own)<20:
        own = np.pad(own,((0,20-len(own)),(0,0)),mode='edge')
    base = np.stack([paths[0],paths[0],blind.mean(0),own])
    z = rng.normal(size=(ROUNDS,N,A.K))/np.sqrt(A.K)
    local = A.fold(bank['path'][idx],s,center)-paths[0]
    a,b = [np.einsum('ijk,klt->ijlt',z,m) for m in [local,blind-blind.mean(0)]]
    phase = np.linspace(-1.,1.,20)[:,None]
    u,v = rng.normal(size=(2,ROUNDS,N,1,5))
    generic = (u+v*phase)*[.13,.06,.09,.13,.12]
    delta = np.stack([a,a,b,generic])
    delta[:,0,0] = 0.
    return base,delta


def practice(a,sim,m,item,bank,center,i):
    r,pt,w,c,latch = item
    t = w['ticks'][0]
    rng = np.random.default_rng([14761212,i])
    base,delta = start(t,pt,w,center,bank,rng)
    histories = [[] for _ in ROLES]
    result = [dict(round=None) for _ in ROLES]
    for k in range(ROUNDS):
        active = [j for j,v in enumerate(result) if not v['round']]
        if not active:
            break
        paths = (base[active,None]+delta[active,k]).reshape(-1,20,5)
        tape = A.drive(t,paths,m.limits)
        z = D.score(a,sim,c,latch,tape)
        cost = loss(z)
        for l,j in enumerate(active):
            hist = histories[j]
            for b in range(l*N,(l+1)*N):
                hist.append((float(cost[b]),paths[b],tape[b],bool(z['legal'][b])))
            best,other = sorted(hist,key=lambda h:h[0])[:2]
            if best[-1]:
                result[j] = dict(round=k+1,loss=best[0],path=best[1].tolist())
                if j==0:
                    u = rng.normal(size=(3,1,5))
                    v = rng.normal(size=(3,1,5))
                    phase = np.linspace(-1.,1.,20)[:,None]
                    noise = .012*(u+phase*v)
                    test = np.tile(best[2],(7,1,1))
                    test[1:,:20] = np.clip(test[1:,:20]+np.concatenate([noise,-noise]),-.8,.8)
                    q = D.score(a,sim,c,latch,test)
                    assert q['legal'][0]
                    result[j]['jitters'] = q['legal'][1:].tolist()
            elif j!=1:
                base[j] = .7*best[1]+.3*other[1]
    return dict(prefix=r['prefix'],family=r['family'],launch=r['launch'],group=r['group'],
                roles=result,costs=[[h[0] for h in hlist] for hlist in histories])


def stats(rows):
    count = np.array([[z['round'] or 5 for z in r['roles']] for r in rows])
    solved = [(count<=k).sum(0).tolist() for k in range(1,ROUNDS+1)]
    robust = sum(sum(r['roles'][0].get('jitters',[]))>=5 for r in rows)
    a,b,c,d = solved[-1]
    return dict(n=len(rows),solved=solved,robust=robust,
                passed=a>=24 and robust>=16 and a>=max(b+4,c,d))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for src in (p,_read(C.PLAN)) for f,h in src['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    bank = dict(np.load(A.BANK))
    center = _read(A.PLAN)['center']
    start_time = process_time()
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,item in enumerate(C.load(m)):
            if item[0]['paid']:
                continue
            f = ROOT/f'case-{i:02}.json.gz'
            if not f.exists():
                v = practice(a,sim,m,item,bank,center,i)
                _write(f,dict(**v,protocol=_hash(PLAN)))
            v = _read(f)
            assert v['protocol']==_hash(PLAN) and v['prefix']==item[0]['prefix']
            rows.append(dict(prefix=v['prefix'],i=i,digest=_hash(f),roles=[
                {k:t for k,t in z.items() if k!='path'} for z in v['roles']]))
            if len(rows)%10==0:
                print(len(rows),stats(rows),round(process_time()-start_time,2),flush=True)
    assert len(rows)==48
    result = stats(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=result,cpu=process_time()-start_time))
    print(result)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
