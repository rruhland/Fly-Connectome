"""CL1020. Verify the rate box first order condition and record matched motion."""
from pathlib import Path
import numpy as np
from . import lift_reserve as study, rate_debt as debt, low_rebound_score as replay, paired_turns as paired
from .lift_reserve import ROOT,ROLES,SCRIPT,sim
from .body_recheck import score

PRIOR = -.05076930859376753


def check(row,ref):
    n = 0
    for t in row['trace']:
        r = t.get('readout')
        if not r:
            continue
        e = t['effect']
        assert ('sustain' in r)==bool(e['n']>=2 or e['cue'])
        if 'sustain' not in r:
            continue
        a = debt.columns(r['weights'],r['h']).reshape(-1,len(debt.TAPS)+1)
        delta = np.r_[r['aim'],np.repeat(r['demand'],len(debt.TAPS))]-r['pending']
        ridge = np.diag([.35**2]+[.016**2*len(debt.TAPS)]*len(debt.TAPS))
        raw = a[:3]@np.linalg.solve(a.T@a+ridge,delta)
        np.testing.assert_allclose(raw,r['raw'],atol=1e-8,rtol=0.)
        slope = PRIOR if row['role']=='prior' else e['slope']
        incoming = e['cue']['rise'] if e['cue'] else -e['request']['incoming']
        sustain = np.clip(-slope*incoming,0,max(0,r['demand']))
        rates = a[:,1:].mean(axis=1)
        left = np.mean(r['pending'][1:])+debt.LIMIT*abs(rates[3:]).sum()
        b = rates[:3]
        np.testing.assert_allclose([sustain,left,*b],[r['sustain'],r['left'],*r['b']],atol=1e-10,rtol=0)
        x = np.clip(r['change'],-debt.LIMIT,debt.LIMIT)
        diff = max(0,sustain-left-b@x)
        start = np.clip(raw,-debt.LIMIT,debt.LIMIT)
        expected = np.clip(start+b*diff/.016**2,-debt.LIMIT,debt.LIMIT)
        np.testing.assert_allclose(x,expected,atol=1e-8,rtol=0)
        n += 1
    return n


def verify(g):
    with sim.experiment(ROOT,SCRIPT,ROLES):
        return score.verify(g)


def movement():
    rows = {}
    for g in range(4):
        for directory,roles in ((sim.source.ROOT,('reset',)),(replay.cross.ROOT,('broad',)),(ROOT,ROLES)):
            for r in sim.job.sim.play.read(directory/f'part-{g}.json.gz'):
                if r['role'] in roles and r['level']==.74:
                    role = r['role'] if directory==ROOT else 'base'
                    rows.setdefault(r['seed'],{})[role] = r
    assert len(rows)==16 and all(len(v)==3 for v in rows.values())
    windows = {k:[] for k in (*ROLES,'base')}
    for v in rows.values():
        blocks = {k:paired.extract(r) for k,r in v.items()}
        n = min(map(len,blocks.values()))
        if n:
            for k,block in blocks.items():
                windows[k].append(paired.measure(block[:n],'measured'))
    return {k:paired.totals(v) for k,v in windows.items()}


def decide(result):
    s = result['scores']
    t,b = s['broad'],s['base']
    a,c = (result['matched'][k] for k in ('broad','base'))
    misses = lambda k:{r['seed'] for r in result['groups'][k] if r['gate'] is None}
    return dict(fourth=t['triple']>=b['triple']+2,pairs=t['pair']>=b['pair'],
                total=result['effects']['base']['active']['drop_best']>0,
                edges=t['ends'].get('edge',0)<=b['ends'].get('edge',0),
                release=result['tests']['base']['permission'] and misses('broad')<=misses('base'),
                motion=result['tests']['base']['moving'],
                matched=all(a[k]<=1.1*c[k] for k in ('turns','fast','jerk')),
                specific=all(t[k]>s['prior'][k] for k in ('all_active','triple')))


def main():
    files = {Path(__file__),debt.FILTERS,Path(debt.__file__),Path(paired.__file__),debt.ROOT/'results.json',
             *[Path('scripts/continual')/(k+'.cjs') for k in ('second_deadline','common_lift','impact_receipt')]}
    result = replay.paired(study,verify,check,files)
    assert min(result['audited'].values())>0
    result['matched'] = movement()
    result['checks'] = decide(result)
    result['advance'] = all(result['checks'].values())
    replay.save(ROOT,result)


if __name__=='__main__':
    main()
