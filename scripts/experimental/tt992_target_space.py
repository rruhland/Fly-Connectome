"""Control the movement through a low dimensional change of the tracked target."""
from pathlib import Path
from time import process_time
from itertools import product
import numpy as np
import sys
from . import tt991_novel_transfer as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

U,S,A,C = T.U,T.S,T.A,T.C
Y,G = U.Y,U.G
ROOT = Path('artifacts/tt992_target_space')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    b = T.H.B
    f = b.ROOT/'observations.json.gz'
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',Path(T.__file__),f,b.PLAN,b.ROOT/'summary.json']
    rows = iter(_read(f)['practice'])
    cut = _read(T.H.PLAN)['cutoff']
    jobs = []
    for src in _read(b.PLAN)['cases'][72:96]:
        for j,pt in enumerate(_read(Path(src))['points']):
            cases = []
            for k,c in enumerate(pt['credit']):
                r = next(rows)
                assert (pt['card']['id'],k,c['legal'])==(r['launch'],r['leg'],r['paid'])
                if r['6-6']>cut:
                    cases.append(dict(k=k,key=r['6'][:6],paid=c['legal']))
            if cases:
                jobs.append(dict(f=src,j=j,cases=cases))
    assert sum(len(b['cases']) for b in jobs)==45
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    unit = np.eye(3)
    corners = np.array(list(product((-1.,1.),repeat=3)))/np.sqrt(3.)
    acts = np.vstack((np.zeros(3),unit,-unit,corners))*[.05,.05,1.2]
    _write(PLAN,dict(pins=p['pins'],jobs=jobs,acts=acts.tolist(),cutoff=cut,
        method='Choose a desired shift of the tracked movement target '
        'at +6 in horizontal position, height and time remaining to '
        'the forearm. Apply it to every subsequent incoming packet '
        'while retaining the original public observation for initial '
        'selection. Keep full motor, timing route and feedback active '
        'under the shifted cue. Reconstruct the adjusted drive on the '
        'archived sensor stream, use closed encoder feedback in the '
        'isolated court. Confirm original commands and awards. '
        'All 45 optically unusual approaches from TT957, 14 variants '
        'each, including six axial alternatives and eight diagonals. '
        'The current award is used only after each attempt. The '
        'surrogate has fixed optical and readout histories, so a live '
        'player will need separate verification.',
        gate='Seek at least 12/17 faults with a successful intervention '
        'and >=43/45 reference agreements. If passed test reuse on '
        'TT969 with updates from practice. Otherwise compare coverage '
        'with TT990 teacher and leave this action space.'))


def target(x,action):
    if x is None or x[4]>=-.85 or not np.any(action):
        return x
    dx,dz,dt = action
    z = list(x)
    z[0] = float(x[0]+dx)
    z[1] = float(x[1]-x[4]*dt/60)
    z[2] = float(x[2]+dz)
    return z


def prior(g,j,k):
    mem = G.Memory('carry',g['start'])
    for i,pt in enumerate(g['points']):
        for l,c in enumerate(pt['credit']):
            if (i,l)==(j,k):
                assert digest_json(mem.state())==pt['windows'][k]['memory']
                return mem
            mem.update(c['eligibility'],c['legal'])
    raise IndexError


def programs(m,mem,pt,c,acts):
    k = c['k']
    w = pt['windows'][k]
    m.pre = w['pre']
    assert T.project(w).tolist()==c['key']
    d,args = T.original(m,pt,k)
    programs = []
    for i,u in enumerate(acts):
        select = Y.Select(m,mem)
        prev = w['pre'][-1]['q']
        tape = []
        for j,v in enumerate(w['ticks']):
            x = v['x'] if j<6 else target(v['x'],u)
            z = select.step(j,x,np.array(v['q']),np.array(prev),np.array(v['ref']),m.limits)
            if i==0:
                assert z.tolist()==pt['actions'][w['t']+j]
            if j>=6:
                tape.append(z)
            prev = v['q']
        programs.append(T.drive(m,w['ticks'],6,tape))
    np.testing.assert_array_equal(d,programs[0])
    return np.array(programs),args


def trial(a,m,b,acts):
    g = _read(Path(b['f']))
    pt = g['points'][b['j']]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    t = 0
    rows = []
    for c in b['cases']:
        w = pt['windows'][c['k']]
        while t<w['t']+6:
            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
            assert not end and not cap
            t += 1
        mem = prior(g,b['j'],c['k'])
        drives,args = programs(m,mem,pt,c,acts)
        assert np.array_equal(a.joints,args[1])
        paid = C.teacher(env,drives,args)[0]
        rows.append(dict(c=c,paid=paid.tolist()))
    return rows


def path(i):
    return ROOT/f'point-{i:02}.json'


def run(slot=2):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Y.motor('early')
    for i,b in enumerate(p['jobs']):
        if path(i).exists():
            continue
        start = process_time()
        with U.Y.course(a),S.C.NEAR.local.partner.enabled([]):
            rows = trial(a,m,b,p['acts'])
        _write(path(i),dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))
        print(i,len(rows),sum(any(r['paid'][1:]) and not r['c']['paid'] for r in rows),flush=True)


def report():
    rows,files,cpu = [],[],0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(path(i)))
        rows.extend(z['rows'])
        cpu += z['cpu']
    y = np.array([r['paid'] for r in rows])
    paid = np.array([r['c']['paid'] for r in rows])
    result = dict(n=len(rows),agreement=int((y[:,0]==paid).sum()),
        ceiling=int(y[~paid,1:].any(1).sum()),gains=y[~paid].sum(0).tolist(),losses=(~y[paid]).sum(0).tolist())
    print(result,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,result=result))


if __name__=='__main__':
    globals()[sys.argv[1]]()
