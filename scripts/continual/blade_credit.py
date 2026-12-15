"""CL097. What would have changed without recent blade feedback?"""
import copy
from pathlib import Path
from time import process_time
import numpy as np
from . import blade_router as r
from .blade_router import _read,_write,digest,b,g,m

ROOT = Path('artifacts/cl097_blade_credit')
ROLES = ('online','frozen','cold','wins','faults','reset')


def dataset(files,exclude=None):
    from scripts.experimental import tt1065_rotary_transfer as body
    src = g.ROOT/'results.json'
    choices = _read(r.DATA)
    for p in (src,r.DATA,r.ROOT/'results.json'):
        files.add(p)
        assert all(digest(k)==h for k,h in _read(p)['pins'].items())
    rows = _read(src)['rows']
    files.update([body.MODEL,r.entry.DATA,b.DATA])
    files.update(Path(o.__file__) for o in (r,m,body))
    arm = body.Arm()
    with np.load(r.entry.DATA) as reg:
        shift = reg['shift'][2]
    shots = {}
    for path in sorted(r.ROOT.glob('shots-*.json')):
        files.add(path)
        assert all(digest(k)==h for k,h in _read(path)['pins'].items())
        with np.load(path.with_suffix('.npz')) as f:
            packet = dict(f)
        limits = packet.pop('limits')
        for j,n in enumerate(packet['n']):
            shots[n] = {k:z[j] for k,z in packet.items()}
    practice = m.Residual(24)
    with np.load(b.DATA) as f:
        for n,(a,_,i,j,k) in enumerate(f['index']):
            if n==exclude:
                continue
            src = b.PANELS[a][1]/f'fixed-{i:02}.json.gz'
            files.add(src)
            seq = _read(src)['points'][j]['windows'][k]['ticks']
            t = rows[n]['seen'][2]*15
            z = np.interp(t,np.arange(len(seq)),arm.pose([u['q'] for u in seq])[:,2])+shift
            v = r.features(seq[0],f['u'][n],np.array(rows[n]['single']),limits)
            practice.observe(v,np.array([z-1.,0.,0.]))
    trials = []
    for rec in rows[41:]:
        n = rec['n']
        packet = shots[n]
        pred = np.array(rec['single'])
        x = r.features(packet,packet['original'],pred,limits)
        z = rec['seen'][1]-rec['gap'][-1]/1000
        fixed = r.ROLES.index('fixed')
        single = r.ROLES.index('single')
        np.testing.assert_array_equal(packet['values'][fixed-1],packet['values'][single-1])
        np.testing.assert_array_equal(packet['survived'][fixed],packet['survived'][single])
        won = packet['survived'][[0,single]]
        assert won[0,4]==rec['paid']
        trials.append(dict(n=n,key=x,ball=pred[1],z=z,block=tuple(packet['index'][:3]),
                           score=np.column_stack((won[:,4],won.all(1)))))
    return practice,trials,choices['decisions']['single']


def play(practice,trials,role):
    memory = m.Residual(24) if role=='cold' else copy.deepcopy(practice)
    block = None
    result = []
    for record in trials:
        if role=='reset' and block!=record['block']:
            memory = copy.deepcopy(practice)
        block = record['block']
        x = record['key']
        estimate = 1.+memory.predict(x)[0]
        choose = int(record['ball']-estimate>.076)
        legal,nine = record['score'][choose]
        result.append([record['n'],estimate,choose,legal,nine,1000*abs(record['z']-estimate)])
        if choose or role=='frozen' or (role=='wins' and not legal) or (role=='faults' and legal):
            continue
        memory.observe(x,np.array([record['z']-1.,0.,0.]))
    return np.array(sorted(result))


def order(trials,rng):
    for panel in (0,1):
        groups = {}
        for q in trials:
            if q['block'][0]==panel:
                groups.setdefault(q['block'],[]).append(q)
        blocks = list(groups.values())
        for i in rng.permutation(len(blocks)):
            yield from blocks[i]


def sensitivity(files):
    rows = _read(g.ROOT/'results.json')['rows']
    with np.load(b.DATA) as f:
        t = np.ceil([z['seen'][2]*15 for z in rows[:41]])
        app = f['approach'][:,0]
        ids = np.flatnonzero((app[:,0]*60<=t)&(app[:,18]==1.))
    assert ids.tolist()==[23]
    reduced = rows[:23]+rows[24:]
    preds = g.replay(reduced)
    err = 1000*abs(np.array([p['carry'][1] for p in preds])-np.array([z['seen'][1] for z in rows[41:]]))
    warm,stream,_ = dataset(files,23)
    out = {k:play(warm,stream,k) for k in ROLES}
    return dict(omitted=23,mae=[float(v.mean()) for v in (err,err[:23],err[23:])],
                totals={k:v[:,3:5].sum(0).astype(int).tolist() for k,v in out.items()})


def run():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    practice,trials,check = dataset(files)
    results = {k:play(practice,trials,k) for k in ROLES}
    a = results['online']
    for c in check:
        n = c['n']
        np.testing.assert_allclose(a[n,:3],[n,c['estimate'],c['high']],atol=1.e-10)
    counts = {}
    for name,v in results.items():
        counts[name] = dict(selected=int(v[:,2].sum()),legal=int(v[:,3].sum()),nine=int(v[:,4].sum()),
            error=float(v[:,5].mean()),different=np.flatnonzero(a[:,2]!=v[:,2]).tolist(),
            gained=[np.flatnonzero(a[:,i]>v[:,i]).tolist() for i in (3,4)],
            lost=[np.flatnonzero(a[:,i]<v[:,i]).tolist() for i in (3,4)])
    rng = np.random.default_rng(9715)
    totals = []
    for _ in range(128):
        shuffled = list(order(trials,rng))
        d = np.stack([play(practice,shuffled,k) for k in ROLES])
        totals.append(np.column_stack([d[:,:,3:5].sum(1),(d[:,:,2]!=d[0,:,2]).sum(1)]))
    totals = np.array(totals,dtype=int)
    ball = next(t['ball'] for t in trials if t['n']==10)
    gaps = {k:float(1000*(ball-v[10,1])) for k,v in results.items()}
    reduced = sensitivity(files)
    result = dict(cpu=process_time()-start,recorded=counts,roles=ROLES,means=totals.mean(0).tolist(),
                  height_gap_10_mm=gaps,sensitivity=reduced,
                  shuffled=totals.tolist(),pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    _write(ROOT/'results.json',result)
    for k,v in zip(ROLES,result['means']):
        print(k,counts[k],v)
    print(result['cpu'])


if __name__=='__main__':
    run()
