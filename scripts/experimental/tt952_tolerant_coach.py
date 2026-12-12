"""Does earlier access or robustness selection buy tolerant causal demonstrations?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt951_full_window_coach as C
from .tt4_transfer_trial import _read,_write,_hash

A,L,T,S = C.A,C.L,C.T,C.S
ROOT = Path('artifacts/tt952_tolerant_coach')
PLAN = ROOT/'protocol.json'


def lead(w):
    for idx,v in enumerate(w['pre']):
        x = v['x']
        if x is not None and x[4]<-.85 and x[1]<=.10:
            return len(w['pre'])-idx
    return 0


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(C.PLAN)
    s = _read(C.ROOT/'summary.json')
    assert not s['advance'] and s['agreement']==29 and len(s['saved'])==8
    files = [Path(__file__),C.PLAN,Path(C.__file__),C.ROOT/'summary.json']
    cases = []
    for i,b in enumerate(p['jobs']):
        f = C.path(i)
        assert _hash(f)==s['files'][i]
        files.append(f)
        for c,r in zip(b['cases'],_read(f)['rows'],strict=True):
            if r['idx'] not in p['hard']:
                continue
            pt = A.episode(b['job'])
            w = pt['windows'][c['k']]
            n = lead(w)
            assert 0<n<len(w['pre'])
            cases.append(dict(job=b['job'],k=c['k'],idx=r['idx'],src=str(f),lead=n))
    assert len(cases)==9
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(cases=cases,method='TT951 selected the smallest legal change '
        'at onset. Compare to moving the start to the first incoming '
        'observation at y <=0.10 in the public history. Keep the '
        'remaining teacher setup and random draws identical. For each '
        'start compare least alteration with selection for repeatability '
        'among up to six diverse legal proposals using six perturbations. '
        'Rescore both selections on twelve unseen perturbations of the '
        'same amplitude. Native binary practice environment, earlier '
        'history from recorded encoders, teacher only.',
        gate='At least five of nine legal under nine or more of twelve '
        'held noise draws to supply demonstrations. Prefer onset unless '
        'earlier adds at least two robust movements. Require strict '
        'improvement over least change to prefer stability selection. '
        'If neither time passes, do not iterate on these search rules.')
    _write(PLAN,p)


def block(m,pt,k,n):
    w = pt['windows'][k]
    h = w['pre'][-n-1:]+w['ticks']
    q,prev,ref = map(np.array,(h[1]['q'],h[0]['q'],h[1]['ref']))
    d = np.zeros((C.N,5))
    args = (m.actor.gain,q,prev,ref,m.limits[0])
    for j,v in enumerate(h[1:C.N+1]):
        body = L.D.F.B.body(v['q'],h[j]['q'],v['ref'])
        d[j] = np.asarray(pt['actions'][w['t']-n+j][:5])+m.actor.gain@body
    return d,args


def diversity(z):
    if not z['legal']:
        return []
    allwins = np.unique([coeff for r in z['history'] for coeff,y in zip(
        r['coeff'],r['legal'],strict=True) if y],axis=0)
    ix = int(np.argmin((allwins**2).sum(1)))
    selected = [ix]
    while len(selected)<min(6,len(allwins)):
        distances = np.min(((allwins[:,None]-allwins[selected])**2).sum(2),axis=1)
        selected.append(int(np.argmax(distances)))
    return allwins[selected]


def trial(a,m,pt,c):
    i = c['idx']
    k = c['k']
    n = c['lead']
    w = pt['windows'][k]
    assert lead(w)==n
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=L.F.native.Rollout(a,1)))
    cursor = 0
    result = {}
    for label,j in (('early',n),('onset',0)):
        while cursor<w['t']-j:
            end,cap,_ = A.O.advance(a,np.array(pt['actions'][cursor]))
            assert not end and not cap
            cursor += 1
        d,args = block(m,pt,k,j)
        assert np.array_equal(a.joints,args[1])
        assert not C.teacher(env,d[None],args)[0][0]
        if j:
            z = C.learn(env,d,args,np.random.default_rng(951121226+i))
        else:
            z = next(r for r in _read(Path(c['src']))['rows'] if r['idx']==i)['lesson']
        basis = np.zeros((C.N,3))
        basis[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
        sample = diversity(z)
        if not len(sample):
            result[label] = dict(lesson=z,n=0,score=[0,0])
            continue
        drives = d+basis@sample.reshape(-1,3,5)
        assert np.allclose(drives[0],z['drive'])
        assert C.teacher(env,drives,args)[0].all()
        rng = np.random.default_rng(952121226+i)
        def evaluate(x,num):
            noise = basis@(rng.normal(size=(num,3,5))*.02)
            ok,_,_ = C.teacher(env,(x[:,None]+noise).reshape(-1,C.N,5),args)
            return ok.reshape(len(x),num).astype(int)
        train = evaluate(drives,6)
        index = int(np.argmax(train.sum(1)))
        picked = drives[[0,index]]
        test = evaluate(picked,12)
        result[label] = dict(lesson=z,n=len(drives),drives=drives.tolist(),index=index,
            train=train.tolist(),test=test.tolist(),score=test.sum(1).tolist())
    return result


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    for i,c in enumerate(p['cases']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            pt = A.episode(c['job'])
            family = A.R.family if c['job']['tag']=='trio' else A.G.Z.family
            with A.G.context(a),A.patch.object(A.P,'family',family),S.C.NEAR.local.partner.enabled([]):
                rows = trial(a,m,pt,c)
            _write(f,dict(protocol=_hash(PLAN),c=c,rows=rows,cpu=process_time()-t))
        r = _read(f)
        assert r['c']==c and r['protocol']==_hash(PLAN)
        print(c['idx'],c['lead'],{k:v['score'] for k,v in r['rows'].items()},flush=True)


def report():
    scores = dict(early=[],onset=[])
    files,cpu = [],0.
    for i,c in enumerate(_read(PLAN)['cases']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and z['c']==c
        for key in scores:
            scores[key].append(z['rows'][key]['score'])
        files.append(_hash(path(i)))
        cpu += z['cpu']
    counts = {k:(np.asarray(v)>=9).sum(0).tolist() for k,v in scores.items()}
    when = 'early' if max(counts['early'])>=max(counts['onset'])+2 else 'onset'
    which = int(counts[when][1]>counts[when][0])
    ok = counts[when][which]>=5
    print(scores,counts,when,which,ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,scores=scores,
                                   counts=counts,when=when,which=which,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
