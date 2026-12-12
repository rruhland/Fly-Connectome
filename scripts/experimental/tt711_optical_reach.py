"""Change the aim of an existing closed-loop movement using public strike error."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt708_stroke_trust as M, tt668_native_crossover as N, tt700_centering_reflex as G
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

O,S,A = N.O,N.S,N.A
ROOT = Path('artifacts/tt711_optical_reach')
PLAN = ROOT/'protocol.json'
ROLES = ('drive','toward','away','left','right','lower','raise','sooner','later')
STEPS = np.array([[-.04,0,0],[.04,0,0],[0,0,-.04],[0,0,.04],[0,-.055,0],[0,.055,0]])


def cases(root):
    meta = _read(root/'summary.json')['results']['drive']
    out = []
    for i,h in enumerate(meta['files']):
        f = root/f'drive-{i:02}.json.gz'
        assert _hash(f)==h
        for j,p in enumerate(_read(f)['points']):
            indices = [k for k,c in enumerate(p['credit']) if c['eligibility']['context'][0]*M.SCALE[0]>=.06]
            if indices:
                out.append(dict(file=str(f),parent=i,point=j,legs=indices,
                                cost=p['windows'][indices[-1]]['t']+len(indices)*400))
    return out


def assign(cases):
    jobs = [[],[],[],[]]
    for c in sorted(cases,key=lambda z:-z['cost']):
        min(jobs,key=lambda job:sum(x['cost'] for x in job)).append(c)
    return jobs


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    with M.context():
        M.T.check()
    chosen = cases(M.ROOT)
    assert sum(len(c['legs']) for c in chosen)==32
    files = [Path(__file__),Path(N.__file__),Path(O.__file__),Path(G.__file__),Path(M.__file__),
             M.PLAN,M.BANK,M.F.MODEL,M.C.S.MODEL,M.ROOT/'summary.json',*[Path(c['file']) for c in chosen]]
    _write(PLAN,dict(jobs=assign(chosen),roles=ROLES,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 32 predicted rim shots on TT708 fixed drive. Reissue signed native prefixes once '
        'per point. At +10 the learned TT691 motor and TT395 map estimate one contact for the '
        'TT655 prior. Shift the input to the learned optical drive by 40 mm along the estimated '
        'tangent from paddle center to ball. Keep actual observations unchanged in all other modules. '
        'Compare reverse shift, six fixed offsets, and ordinary. At most ten active commands with '
        'actual live encoder feedback, then hold through the public award. Check prior command '
        'parity until visible departure, incoming flights, paid labels, reissue all tapes with changed '
        'outcomes. No use of native state by the learned movement. Short historical diagnostic only.',
        gate='Require unchanged labels on 32/32. Test directed transfer on TT710 only if >=4 net '
        'rescues, <=2 losses, and better than reverse. For learning a new direction require the '
        'hindsight union of nine actions to rescue >=10/14 including two immediate faults. '
        'Otherwise move upstream. Report fixed comparisons without selecting a winner.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def shifts(tangent):
    toward = .04*tangent/max(np.linalg.norm(tangent),.01)
    return np.vstack([np.zeros(3),toward,-toward,STEPS])


def actions(model,w):
    x,q,prev,ref = [np.array(w[k]) for k in ('x','q','prev','ref')]
    base = np.array(w['drive'])
    s = M.F.B.body(q,prev,ref)
    z = G.projection(s[None,:],x[None,:],base.reshape(1,-1),model.actor,
                     model.limits,model.body,model.mapper)
    tangent = G.tangent(z)[0]
    assert z[0,4]>=.06
    drives = []
    for d in shifts(tangent):
        k = M.D.E.T.J.key(x+np.r_[d,0.,0.,0.],q,ref,prev)
        drives.append(model.actor.opt.predict(k[:6])[-50:].reshape(10,5))
    np.testing.assert_array_equal(base,drives[0])
    return drives,tangent.tolist()


def branch(model,pt,leg):
    a = S.M.WORLD[0][0]
    w,c = pt['windows'][leg],pt['credit'][leg]
    assert c['eligibility']['action']==1
    d = pt['placements']['delivered'][leg]
    case = dict(leg=leg,arrival=A.receipts.arrival(pt['events'],d))
    h = [dict(q=w['prev']),w]
    drives,tangent = actions(model,w)
    state = O.save(a)
    results = []
    for j,drive in enumerate(drives):
        rec = N.execute(case,state,h,drive,model.actor,False)
        if not j:
            n = min(len(w['ticks']),len(rec['tape']))
            assert n>0 and rec['tape'][:n]==pt['actions'][w['t']+10:w['t']+10+n]
            assert rec['legal']==c['legal']
            if c['legal']:
                assert list(rec['landing'])==[
                    e['location'] for e in pt['events'] if e['kind']=='legal_return' and e['side']==1][leg+1]
        if not j or rec['legal']!=c['legal']:
            replay = O.branch(case,state,np.array(rec['tape']))
            assert (rec['legal'],rec['ticks'],rec['events'])==(replay['legal'],replay['ticks'],replay['events'])
            rec['replayed'] = True
        results.append(rec)
    O.load(a,state)
    return dict(case,first=leg==0 and pt['opening_count']==0,tangent=tangent,results=results)


def trial(model,c):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    pt = _read(Path(c['file']))['points'][c['point']]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    cursor = 0
    rows = []
    for leg in c['legs']:
        w = pt['windows'][leg]
        t = w['t']+10
        assert t>cursor
        for u in pt['actions'][cursor:t]:
            prev = a.joints.copy()
            end,cap,_ = O.advance(a,u)
            assert not end and not cap
            ref = np.clip(ref+stride*u,lo,hi)
        assert (a.joints.tolist(),prev.tolist(),ref.tolist())==(w['q'],w['prev'],w['ref'])
        rows.append(branch(model,pt,leg))
        cursor = t
    return rows,cursor


def path(c):
    return ROOT/f"point-{c['parent']:02}-{c['point']}.json.gz"


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for c in p['jobs'][part]:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            rows,ticks = trial(model,c)
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,ticks=ticks,cpu=process_time()-start))
        print(c['parent'],c['legs'],round(process_time()-start,2),flush=True)


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run(int(sys.argv[1]))
