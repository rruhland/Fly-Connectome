"""How much of the on-policy coaching advantage fits in a low-dimensional feedback movement?"""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from scipy.fft import dct,idct
from . import tt738_drive_coach as C, tt724_opening_lessons as L
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt740_movement_code')
PLAN = ROOT/'protocol.json'
M,U = C.M,L.U
ROLES = ('original','teacher','early','late','pca8','pca16','pca32','cosine20','cosine40','cosine60')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    C.check()
    src = C.ROOT/'summary.json'
    assert _read(src)['results']['advance']
    p = M.F.check()
    files = [Path(__file__),Path(C.__file__),Path(U.__file__),Path(U.R.__file__),U.E.F.CPP,
             M.F.MODEL,C.PLAN,src,*[C.path(i) for i in range(44)],*[Path(g['file']) for g in p['games']]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Compare TT738 coach and actual opening of ordinary drive with original TT655 '
        'finish in TT670 rehearsal on all 44 public histories. Encode coach as 20 rate-plus-gain '
        'vectors using real encoder states. After the last active command encode held rates. '
        'Decode with live joint feedback. Cross the halves. Fit PCA to 960 separate whole '
        'TT476 teacher drives, preserving 8, 16, 32 coordinates. Also preserve 2, 4 or 6 cosine '
        'coefficients per joint per half. Supply exact codes for diagnosis only. Original sight '
        'through +10 for all. No selection at deployment or native result.',
        gate='Require ordinary and exact teacher to match >=39/44 actual labels each. A compact '
        'code of <=40 values must preserve >=16/18 physical rescues and >=19/20 old paid '
        'controls. Choose smallest qualifying dimension. Report number of rescues requiring '
        'coherent transfer of both halves.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def encode(h,u,gain):
    assert len(h)>=21 and 10<=len(u)<=20
    states = np.stack([M.F.B.body(h[j]['q'],h[j-1]['q'],h[j]['ref']) for j in range(1,21)])
    rates = np.zeros((20,5))
    rates[:len(u)] = np.array(u)[:,:5]
    return rates+states@gain.T


def lessons(gain):
    stride = M.D.prior.limits()[0]
    out = []
    for g in M.F.check()['games']:
        for h,t,_,_,_ in M.F.D.E.T.examples(g):
            history = h[t-11:t+20]
            refs = np.array([v['ref'] for v in h[t-10:t+11]])
            out.append(encode(history,np.diff(refs,axis=0)/stride,gain))
    out = np.stack(out)
    with np.load(M.F.MODEL) as z:
        np.testing.assert_allclose(out[:,10:],z['values'][:,2],rtol=0,atol=1.e-10)
    return out


def basis(earlier):
    y = earlier.reshape(len(earlier),100)
    mu = y.mean(0)
    return mu,np.linalg.svd(y-mu,full_matrices=False)[2]


def compress(y,bank):
    mu,b = bank
    for n in (8,16,32):
        yield (mu+((y.ravel()-mu)@b[:n].T)@b[:n]).reshape(20,5)
    for n in (2,4,6):
        c = dct(y.reshape(2,10,5),axis=1,norm='ortho')
        c[:,n:] = 0.
        yield idct(c,axis=1,norm='ortho').reshape(20,5)


def task(r,lesson,bank,gain):
    assert lesson['case']==r['case']
    h = r['history'][:25]
    c = r['case']
    u = _read(Path(c['origin']))['points'][c['point']]['actions']
    t = r['onset']
    assert C.digest_json(u[:t+10])==r['prefix']
    exact = encode(lesson['history'][13:34],lesson['tape'],gain)
    return h,u[t:t+10],exact,list(compress(exact,bank))


def trial(item):
    start = process_time()
    h,base,exact,codes = item
    limits = M.D.prior.limits()
    actor = U.actor
    k = M.D.E.T.J.key(h[24]['x'],h[24]['q'],h[24]['ref'],h[23]['q'])
    original = actor.opt.predict(k[:6])[-50:].reshape(10,5)
    def evaluate(code,finishes):
        def command(j,x,q,prev,ref):
            return np.array(base[j]) if code is None else actor.act('optical',code[j],q,prev,ref,limits)
        body = U.R.prepare(U.T.grader,h,limits,command)
        return U.E.grade(U.T.grader,np.stack(finishes),actor.gain,*body,limits[0])
    a,b = evaluate(None,[original,exact[10:]])
    c,d = evaluate(exact,[original,exact[10:]])
    v = [evaluate(code,[code[10:]])[0] for code in codes]
    return np.stack([a,d,c,b,*v]),process_time()-start


def stats(y,old,wins):
    rescued = ~old&wins
    preserved = (y&rescued[:,None]).sum(0)
    paid = (y&old[:,None]).sum(0)
    parity = [int(sum(y[:,0]==old)),int(sum(y[:,1]==wins))]
    valid = min(parity)>=39
    choices = [j for j in [4,5,7,6,8] if preserved[j]>=16 and paid[j]>=19 and valid]
    coherent = int(sum(rescued&y[:,1]&~y[:,2]&~y[:,3]))
    return dict(legal=y.sum(0).tolist(),rescues=preserved.tolist(),paid=paid.tolist(),parity=parity,
                coherent=coherent,valid=valid,choice=ROLES[choices[0]] if choices else None)


def run():
    check()
    r = C.material()
    data = [_read(C.path(i)) for i in range(len(r))]
    with np.load(M.F.MODEL) as z:
        gain = z['gain']
    start = process_time()
    b = basis(lessons(gain))
    tasks = [task(v,z,b,gain) for v,z in zip(r,data,strict=True)]
    setup = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        v,cpu = zip(*pool.map(trial,tasks,chunksize=1))
    grades = np.stack(v)
    y = grades[:,:,1].astype(bool)
    out = stats(y,np.array([u['case']['paid'] for u in r]),np.array([u['replay']['legal'] for u in data]))
    out.update(fit=setup,cpu=sum(cpu))
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=out,grades=grades.tolist()))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
