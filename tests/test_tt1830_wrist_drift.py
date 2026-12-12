from pathlib import Path
from scripts.experimental import tt1831_wrist_audit as A, tt1832_wrist_memory as M
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_wrist_observation_replay():
    s = A.audit()
    assert _read(A.ROOT/'summary.json')==s
    assert s['improved'] and s['ten']=={'online':4,'frozen':2}
    assert {r['seed'] for r in s['rows']}.isdisjoint(a for a,k in A.W.L.JOBS)
    assert len(s['rows'])==6
    for r in s['rows']:
        assert r['online']['rise_mm'][0]==r['frozen']['rise_mm'][0]
        assert r['online']['censored'] and r['online']['missing_after']==0


def test_long_wrist_commands_and_retention():
    p = _read(M.PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    s = _read(M.ROOT/'summary.json')
    assert s['protocol']==_hash(M.PLAN) and len(s['rows'])==3
    assert all(seed not in p['seeds'] for seed,k in A.W.JOBS)
    for row in s['rows']:
        inputs = M,p,row['seed'],row['key'],row['view']
        a,d = A.sample(*inputs,'drift',M.L.Drift)
        b,t = A.sample(*inputs,'latest',M.T.Latest)
        assert row['diff']==A.compare(a,b)>d['updates'][1]['tick']
        assert d['updates'][:1]==t['updates'][:1]
        assert d['count']==44 and t['count']==43 and d['censored'] and t['censored']
        assert row['drift']['mae_mm']<row['latest']['mae_mm']
