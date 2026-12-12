"""Does a lag in the lateral motion at onset cost broad mixed returns?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1106_causal_preparation as R, tt1185_switch_audit as S
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1195_lateral_readiness')
PLAN = ROOT/'protocol.json'
ROWS = ROOT/'rows.json.gz'
P, V, T = R.P, R.V, R.T
ROLES = ('stock', 'correct', 'reverse')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(R.__file__), Path(S.__file__), S.PLAN, R.PLAN, V.PLAN,
             T.PLAN, T.ROOT/'summary.json', P.PLAN, P.OBS, P.REF, Path(T.E.__file__),
             T.E.A.B.V.P.RESPONSE, Path(T.E.Body.__file__)]
    files.extend(T.ROOT.glob('cuts-??.npz'))
    groups = {k:v for k,v in _read(S.PLAN)['cohorts'].items() if k in ('957','969','994')}
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN, dict(pins=pins, groups=groups, roles=ROLES,
        method='On TT957 and TT969 the base and wrist already tracked onset lateral '
        'position closely in an exploratory look. Use rounded common slopes for '
        'a corrective test on known historical panels. Project x to y=-1.4 m '
        'at onset, ignore |x|<0.20 m. Compare the base and wrist to -2.1x and '
        '1.89x-.72 rad. Close up to .11 rad along that joint direction in six '
        'controls. Also push the other way with the same inverse. TT1106 '
        'refreshes the finish with changed encoders and archived camera packets. '
        'TT957 is a +6 novelty subset, TT969 is unselected. TT994 contributes '
        'only to the history analysis. For all later shots compare held-game '
        'prediction error for lateral angle from current optics alone or adding '
        'previous side. Grade actual switches only after choosing commands.',
        gate='Test the lagged subset, signed residual at least .08 rad short of '
        'the side, as primary. Require every baseline label, at least two net '
        'saves on TT969, more wins than reversed, no decrease on TT957 and no '
        'lost opening for live follow-up. Report all wide and multiple changes. '
        'No promotion or reach exclusion.'))


def project(x):
    return x[0]+(-1.4-x[1])*x[3]/x[4]


def lateral(q):
    return (-q[0]+.9*(q[4]+.72))/1.81


def residual(x, q):
    return 2.1*project(x)-lateral(q)


def correction(agent, x, q, prev, ref, sign=1):
    """Public optical packet, encoders and reference only."""
    if x is None or x[4] >= -.85 or abs(project(x)) < .20:
        return np.zeros((6, 5))
    offset = sign*np.clip(residual(x, q), -.11, .11)
    body = T.E.Body.body(q, prev, ref)
    _, rates = agent.base(x, body)
    return agent.edit(offset*np.array([-1., 0., 0., 0., .9]), rates)


def history(paths):
    """Test predictability on whole held games. No predicted values enter play."""
    rows = []
    for i,f in enumerate(paths):
        for pt in _read(Path(f))['points']:
            for prev, w in zip(pt['windows'], pt['windows'][1:]):
                old = prev['ticks'][6]['x']
                for j in (-6,0,6):
                    s = w['ticks'][j] if j >= 0 else w['pre'][j]
                    v = s['x']
                    if old is None or old[4] >= -.85 or v is None or v[4] >= -.85:
                        continue
                    rows.append((i,j,project(old),project(v),lateral(s['q']),*v))
    arr = np.array(rows)
    result = {}
    for j in (-6,0,6):
        data = arr[arr[:,1] == j]
        game, _, prev, side, angle = data.T[:5]
        x = np.c_[np.ones(len(data)),data[:,5:],side,side**2,side**3,prev]
        errors = np.zeros((len(data),2))
        for i in np.unique(game):
            train = game != i
            for k,z in enumerate((x[:,:-1],x)):
                b = np.linalg.lstsq(z[train],angle[train],rcond=None)[0]
                errors[~train,k] = z[~train]@b-angle[~train]
        result[str(j)] = dict(n=len(data),current_r=float(np.corrcoef(side,angle)[0,1]),
            rmse=np.sqrt(np.mean(errors**2,axis=0)).tolist())
    return result


def evaluate(m, agent, mem, sim, args, pt, k):
    w = pt['windows'][k]
    a = w['ticks'][0]
    x, q, prev, ref = a['x'], a['q'], w['pre'][-1]['q'], a['ref']
    if abs(project(x)) < .20:
        return
    delta = np.stack([np.zeros((6,5))]+[correction(agent,x,q,prev,ref,s) for s in (1,-1)])
    tape = pt['actions'][w['t']:]
    d, hand = R.raw(m,mem,w,tape)
    touch = V.table_contact(pt['events'],w['t'])
    _, trace = R.trial(sim,args,np.repeat(d[None],3,axis=0),hand,delta,touch)
    drives, hands = zip(*(R.raw(m,mem,w,tape,h) for h in trace),strict=True)
    paid, states = R.trial(sim,args,np.stack(drives),np.asarray(hands),delta,touch)
    np.testing.assert_allclose(states[:,:7,6:11],trace[:,:7,6:11],rtol=0.,atol=1e-10)
    actual = pt['credit'][k]['legal']
    assert actual == paid[0]
    switch = list(S.offers(pt))[k]
    lag = float(np.sign(project(x))*residual(x,q))
    changes = {}
    for j in (6,10):
        values = lateral(states[:,j,6:11].T)
        changes[str(j)] = (np.sign(residual(x,q))*(values-values[0])).tolist()
    return dict(launch=pt['card']['id'],leg=k,opening=not (k+pt['opening_count']),
        side=project(x),lag=lag,lagged=lag>=.08,changes=switch['n'],
        paid=paid.tolist(),motion=changes)


def summarize(rows):
    awards = np.array([r['paid'] for r in rows],bool).reshape(-1,3)
    opening = np.array([r['opening'] for r in rows],bool)
    return dict(n=len(rows), wins=awards.sum(0).tolist(),
        saved=(~awards[:,:1]&awards).sum(0).tolist(),
        lost=(awards[:,:1]&~awards).sum(0).tolist(),
        opening_lost=(opening[:,None]&awards[:,:1]&~awards).sum(0).tolist(),
        motion={j:np.median([r['motion'][j] for r in rows],axis=0).tolist()
                for j in ('6','10') if rows})


def run():
    p = _read(PLAN)
    for pins in [p['pins'],*p['groups'].values()]:
        assert all(_hash(Path(f)) == digest for f,digest in pins.items())
    start = process_time()
    result = {k:history(paths) for k,paths in p['groups'].items()}
    print('History',result,flush=True)
    a = P.F.referee()
    agent, m = T.E.Preparation(None), R.Y.motor('early')
    rows = {'957':[], '969':[]}
    with R.Y.course(a), V.H.S.C.NEAR.local.partner.enabled([]):
        sim = V.H.A.L.F.native.Rollout(a,1)
        inputs = R.matching()
        for tag,i,pt,k,off,args in V.cases(a):
            if off:
                continue
            group,mem = next(inputs)
            assert group == ('practice' if tag == 'TT957+0' else 'transfer')
            row = evaluate(m,agent,mem,sim,args,pt,k)
            if row:
                rows[tag[2:5]].append(dict(i=i,**row))
        assert next(inputs,None) is None
    stats = {}
    for cohort,data in rows.items():
        stats[cohort] = dict(wide=summarize(data),
            lagged=summarize([r for r in data if r['lagged']]),
            multiple=summarize([r for r in data if (r['changes'] or 0)>=2]))
    first,second = [stats[k]['lagged'] for k in ('957','969')]
    advance = (second['wins'][1]>=second['wins'][0]+2 and
               second['wins'][1]>second['wins'][2] and first['wins'][1]>=first['wins'][0]
               and not first['opening_lost'][1] and not second['opening_lost'][1])
    print(stats,advance,process_time()-start,flush=True)
    _write(ROWS,rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(ROWS),
        history=result,stats=stats,advance=advance,cpu=process_time()-start))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions', nargs='+', choices=('design','run'))
    for action in parser.parse_args().actions:
        globals()[action]()
