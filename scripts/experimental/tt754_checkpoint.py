"""Bind the first 100-plus game to a physical witness and the online decision trace."""
from collections import Counter
from pathlib import Path
from . import tt754_report as R
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

P = R.P


def verify():
    p = P.T.check()
    f = P.T.path('carry',0)
    ref = P.T.path('reset',0)
    frozen = P.T.path('frozen',0)
    source = _read(f)
    proof = P.ROOT/'witness-00.json.gz'
    w = _read(proof)
    assert w['source']==_hash(f) and w['protocol']==source['protocol']==_hash(P.PLAN)
    assert w['verifier']==_hash(Path(R.W.__file__))
    assert source['role']=='carry' and source['complete'] and source['reused']==0
    assert source['returns']==w['returns']==P.M.A.S.match.verify_stream(source,p['deck'],0)
    assert source['returns']>=100 and len(source['points'])==len(w['points'])==1
    pt = source['points'][0]
    evidence = w['points'][0]
    assert evidence['controls']==w['controls']==len(pt['actions'])
    assert evidence['clearance']['clear'] and not evidence['clearance']['penetration_samples']
    assert evidence['stats']['answered']==evidence['stats']['near']==source['returns']
    for key in ('actions','placements','events'):
        assert evidence[key+'_sha256']==digest_json(pt[key])
    assert pt['reason']=='arm_fault'
    memory = P.Memory('carry')
    assert source['start']==memory.state()
    _,memory = P.replay(pt,P.Motor(),memory,audit=True)
    successor = P.T.path('carry',1)
    assert memory.state()==source['end']==_read(successor)['start']
    reset = _read(ref)['points'][0]
    for key in ('actions','events','windows','credit','placements'):
        assert reset[key]==pt[key]
    fixed = _read(frozen)['points'][0]
    split = next(j for j,(a,b) in enumerate(zip(pt['actions'],fixed['actions'])) if a!=b)
    i = next(i for i,c in enumerate(pt['credit']) if c['onset']+10==split)
    assert pt['windows'][i]['ticks'][:11]==fixed['windows'][i]['ticks'][:11]
    active,constant = [v['credit'][i]['eligibility'] for v in (pt,fixed)]
    assert active['miss']==constant['miss'] and active['action']!=constant['action']
    trace = []
    for j,c in enumerate(pt['credit']):
        e = c['eligibility']
        if e['action'] or e['miss']>=55:
            trace.append(dict(index=j,legal=c['legal'],**e))
    audit = dict(returns=source['returns'],controls=w['controls'],native_s=evidence['simulated_s'],
        assignment=pt['card']['id'],exposure=pt['card']['exposure'],clearance=evidence['clearance'],
        cpu=w['cpu'],command_cpu=pt['command_cpu_s'],updates=memory.n,limit=memory.cutoff(),
        lanes=Counter(v['observed_lane'] for v in pt['placements']['delivered']),
        first_difference=dict(tick=split,receipt=i,carry=active,fixed=constant),trace=trace,
        pins={str(x.resolve().relative_to(Path.cwd())):_hash(x) for x in
              (Path(__file__),Path(P.__file__),Path(R.W.__file__),P.PLAN,f,ref,frozen,successor,proof)})
    _write(P.ROOT/'verified.json',audit)
    print(audit['returns'],audit['updates'],audit['first_difference'],audit['clearance'])


if __name__=='__main__':
    with P.M.context(),P.C.context(),P.context():
        verify()
