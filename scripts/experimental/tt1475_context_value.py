"""Learn the effect of a public target history in context from paid and missed attempts."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from . import tt1474_transfer_credit as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1475_context_value')
PLAN = ROOT/'protocol.json'
A,V = B.A,B.V
COLS = [0,*range(5,22)]
M = len(COLS)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (A,B,V)]
    files += [Path(__file__),A.BANK,V.BANK,B.PLAN,B.ROOT/'summary.json']
    files.extend(Path(r['f']) for r in _read(B.PLAN)['cases'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Drop all four fixed TT1471 movements. Compare the incumbent with '
        'the local mean, eight neighboring successes and eight neighboring misses. '
        'Learn a kernel ridge value from binary awards using features of the current '
        'onset and original targets. Similar movements share evidence across different '
        'rank and source. Exclude every approach from the same launch ID or physical '
        'release before fitting. No updates on evaluation. Controls include a kernel '
        'tied to rank alone, shuffling all credits within each practice opportunity, '
        'only earlier successful donors and always choosing the local average. '
        'All historical. TT1474 counts inspected beforehand. The same launches '
        'contribute to multiple folds. Require new live verification for gains.',
        gate='Seek four extra legal returns and <=3 lost wins against incumbent. '
        'Beat the rank control, shuffled and always mean. Require no loss on either '
        'side. If unsuccessful stop fitting this value on these records.'))


def packet(r):
    point = A.D.read(Path(r['f']))['points'][r['j']]
    w = point['windows'][r['k']]
    return w['ticks'][0],w['pre'][-1]['q']


def encode(t,previous,center,bank,old):
    x = A.key(t,center)
    s = A.side(t['x'])
    q,ref,prev = [A.fold(v,s,center) for v in (t['q'],t['ref'],previous)]
    state = np.r_[x,(ref-q)/.24,(q-prev)/.06]
    neighbors = V.choose(bank,t,center,0)[[0,2]].ravel()
    mean = A.fold(A.targets(t,center,old)[0][:1],s,center)
    u = np.concatenate([mean,bank['path'][neighbors]])
    z = (u[:,[3,8,12,16]]-q)/[.30,.16,.20,.32,.32]
    motion = z.reshape(len(z),-1)/2
    return state,motion


def kernel(states,moves,rank):
    n = len(states)
    s = np.exp(-cdist(states,states,'sqeuclidean')/18.)
    if rank:
        return np.kron(.25+.75*s,np.eye(M))
    x = moves.reshape(n*(M-1),-1)
    z = np.exp(-cdist(x,x,'sqeuclidean')/9.)
    k = np.zeros((n*M,n*M))
    mask = np.arange(n*M)%M!=0
    k[np.ix_(mask,mask)] = (.15+.85*z)*np.kron(.25+.75*s,np.ones((M-1,M-1)))
    k[::M,::M] = .25+.75*s
    return k


def predict(k,y,rows,use):
    # The deleted-block residual of regularized least squares gives exactly
    # the predictions of refitting without any row of the held launch.
    k = k[np.ix_(use,use)]
    size = len(k)
    eye = np.eye(size)
    inv = solve(k+.55*eye,eye,assume_a='pos')
    y = y[use]
    alpha = inv@(y-.25)
    out = np.zeros_like(y,dtype=float)
    ids = [(r['launch'],r['release']) for r in rows]
    for launch,release in sorted(set(ids)):
        held = np.array([i==launch or h==release for i,h in ids])
        query = np.array([v==(launch,release) for v in ids])
        mask = np.repeat(held,M)[use]
        residual = solve(inv[np.ix_(mask,mask)],alpha[mask],assume_a='pos')
        target = np.repeat(query,M)[use]
        out[target] = y[target]-residual[target[mask]]
    z = np.full((len(use),out.shape[1]),-np.inf)
    z[use] = out
    return z.reshape(len(rows),M,-1)


def select(pred):
    z = pred.copy()
    z[:,0] += .08
    return z.argmax(axis=1)


def report(rows,states,moves):
    legal = np.array([r['legal'] for r in rows])[:,COLS]
    rng = np.random.default_rng(14751212)
    y = np.stack([legal,np.array([rng.permutation(v) for v in legal])],axis=-1).reshape(-1,2)
    k = kernel(states,moves,False)
    idx = np.arange(len(k))%M
    pred = predict(k,y,rows,idx>=0)
    ctrl = predict(kernel(states,moves,True),y[:,:1],rows,idx>=0)
    won = predict(k,y[:,:1],rows,idx<10)
    names = ['prior','value','rank','shuffled','won','mean']
    picks = np.column_stack([np.zeros(len(rows),int),select(pred)[:,0],select(ctrl)[:,0],
                             select(pred)[:,1],select(won)[:,0],np.ones(len(rows),int)])
    v = np.take_along_axis(legal,picks,axis=1)
    stats = {}
    for key in ('all','left','right','earlier','mixed','recent'):
        used = [r for r in range(len(rows)) if key in ('all',rows[r]['family'],rows[r]['group'])]
        z = v[used]
        stats[key] = dict(n=len(z),legal=z.sum(0).tolist(),lost=(~z&z[:,:1]).sum(0).tolist(),
                          saved=(z&~z[:,:1]).sum(0).tolist(),union=int(legal[used].any(1).sum()))
    c = stats['all']['legal']
    passed = (c[1]>=c[0]+4 and stats['all']['lost'][1]<=3 and c[1]>max(c[2],c[3],c[5])
              and all(stats[g]['legal'][1]>=stats[g]['legal'][0] for g in ('left','right')))
    return dict(names=names,stats=stats,picks=picks.tolist(),passed=passed,values=pred[:,:,0].tolist())


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    rows = _read(B.ROOT/'summary.json')['rows']
    bank,old = [dict(np.load(f)) for f in (V.BANK,A.BANK)]
    center = _read(B.PLAN)['center']
    states,moves = map(np.array,zip(*(encode(*packet(r),center,bank,old) for r in rows)))
    np.testing.assert_allclose(states[:,:11],[r['feature'] for r in rows])
    out = report(rows,states,moves)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),**out))
    print(out['names'],out['stats'],out['passed'])


if __name__=='__main__':
    globals()[sys.argv[1]]()
