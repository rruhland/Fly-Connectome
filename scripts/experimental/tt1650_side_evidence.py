"""Do replacements have to demonstrate a prior gain on the same wing?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1607_repeated_cuts as B, tt1602_transfer_values as V
from .tt4_transfer_trial import _read,_write,_hash
U,D,P = V.U,V.U.D,V.U.P
ROOT = Path('artifacts/tt1650_side_evidence')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','online','any_gain','same','opposite','frozen_same']


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (B,V,U,U.A,U.T,D,P.E)]
    files.extend([Path(__file__),U.PLAN,U.BANK,U.ROOT/'summary.json',
                  B.ROOT.parent/'tt1606_reward_trace/summary.json',
                  B.ROOT.parent/'tt1608_first_motion/summary.json'])
    for src in (D,U.C.H,U.C,B):
        files += [src.DATA,src.PLAN,src.ROOT/'summary.json']
        files += [Path(r['f']) for r in _read(src.ROOT/'summary.json')['rows']]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='After learning TT1606 program 17 saved a left and lost a right, '
        'check whether requiring at least one paired rescue on the same side of the '
        'projected +6 camera trajectory helps. Compare any paired rescue, opposite '
        'side, unmodified and same-side frozen values. Veto only, no second choice. '
        'Historical isolated teacher outcomes, prior TT1602 order and thresholds. '
        'Use 97 training shots for each late panel, and also aggregate all 149 '
        'with the current launch and release excluded. Count how many physically '
        'recoverable faults keep an option. Fixed arrivals only. Make no claim from '
        'the two selected cases alone.',gate='Retain the save and avoid loss on '
        'program 17, plus at least two other gains over online and no decline vs '
        'ordinary on the full launch-held sample. Otherwise stop this protection rule.'))


def one(m,r):
    q = np.array(r['early'])
    a = m.choose(q)
    if a and m.condition:
        match = m.wing*r['sign']
        allowed = match!=0 if m.condition=='any_gain' else match==(-1 if m.condition=='opposite' else 1)
        if not (allowed&m.rescue[:,a]).any():
            a = 0
    return q,a


def compare(earlier,test):
    ids = {r['launch'] for r in test}
    releases = {r['release'] for r in test}
    train = [r for r in earlier if r['launch'] not in ids and r['release'] not in releases]
    x = np.array([r['early'] for r in train])
    y = np.array([r['legal'] for r in train])
    signs = np.array([r['sign'] for r in train])
    models = []
    for role in ROLES:
        m = V.Values(x,y.astype(float),'frozen' if role=='frozen_same' else 'prior' if role=='prior' else 'online')
        m.condition = None if role in ('prior','online') else role
        m.wing,m.rescue = signs,y&~y[:,:1]
        models.append(m)
    result = []
    for r in test:
        actions = []
        for m in models:
            q,k = one(m,r)
            actions.append(k)
            m.feedback(q,k,r['legal'][k])
        options = np.array(r['legal'])
        cover = [bool(options.any())]
        for side in (0,1,-1):
            mask = signs!=0 if not side else signs*r['sign']==side
            cover.append(bool((m.rescue[mask]&options).any()))
        result.append(dict(prefix=r['prefix'],launch=r['launch'],picks=actions,
                 paid=options[actions].tolist(),cover=cover))
    return result


def report(rows):
    out = {}
    for k in ('1543','1605'):
        out[k] = compare(rows[:97],[r for r in rows if r['panel']==k])
    out['all'] = []
    for launch in dict.fromkeys(r['launch'] for r in rows):
        out['all'].extend(compare(rows,[r for r in rows if r['launch']==launch]))
    scores = {}
    for k,v in out.items():
        y = np.array([r['paid'] for r in v])
        a = np.array([r['picks'] for r in v])
        scores[k] = dict(n=len(y),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
            lost=(~y&y[:,:1]).sum(0).tolist(),uses=(a>0).sum(0).tolist(),
            coverage=np.array([r['cover'] for r in v])[~y[:,0]].sum(0).tolist())
    others = sum(int(r['paid'][3])-int(r['paid'][1]) for r in out['all'] if r['launch'] not in (11157,4987))
    saved = all(any(r['launch']==launch and r['paid'][3] and r['picks'][3]==a for r in out[k])
                for k,launch,a in [('1543',11157,17),('1605',4987,0)])
    b = scores['all']['legal']
    return dict(out=out,stats=scores,other_gain=others,passed=bool(saved and others>=2 and b[3]>=b[0]))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    start = process_time()
    rows = _read(U.ROOT/'summary.json')['rows']
    for row,(panel,r,pt,w,c,latch) in zip(rows,U.cases(m),strict=True):
        assert row['prefix']==r['prefix']
        row['sign'] = U.A.A.side(w['ticks'][6]['x'])
    with np.load(U.BANK) as d:
        params,coef = d['params'],d['coef']
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in B.load(m,6):
            u = U.moves(w['ticks'][:7],m.limits,coef,params)
            z = D.score(a,sim,c,latch,np.concatenate([D.tape(pt,w['t']+6)[None],u]))
            assert z['legal'][0]==r['paid']
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['checks'][1]['exit'],atol=1.e-7,rtol=0.)
            rows.append(dict(panel='1605',prefix=r['prefix'],sign=U.A.A.side(w['ticks'][6]['x']),
                legal=z['legal'].tolist(),**U.A.case(pt,r['leg'],_read(U.A.PLAN)['center'])))
    assert len(rows)==149
    s = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start,**s))
    print(s['stats'],s['other_gain'],s['passed'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
