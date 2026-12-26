"""CL1458. Boundaries, missing evidence, terminal reads, independent replay pins."""
from hashlib import sha256
import json
from pathlib import Path

from scripts.continual import support_hold as check


def test_strict_windows():
    assert check.camera(200,130,30,132)==dict(ok=False,gap_ms=170,brief=False,wrist=False)
    assert check.camera(200,131,31,133)==dict(ok=True,gap_ms=169,brief=True,wrist=True)
    assert check.camera(200,None,190,None)==dict(ok=False,gap_ms=10,brief=True,wrist=False)


def test_pre_activation_support_and_newer_blank():
    def row(now,marks,active=True,stopped=False):
        obs = dict(now=now,samples=[p for s,p in marks],frames=[(s,None) for s,p in marks],
                   hand=[None]*len(marks))
        return dict(obs=obs,started=active,stopped=stopped)
    trace = [row(.0,[(0,True)],False),row(.033,[]),
             row(.066,[(.040,True),(.051,None)]),row(.100,[(.089,True)]),
             row(.133,[(.115,None)],stopped=True)]
    rows = check.native(trace)
    assert [r['ok'] for r in rows]==[True,False,True]
    decision,support = check.plan(rows)
    assert decision==dict(cut=1,reason='native',limit=3)
    test = check.rescue([0,1,2,2],decision,support)
    assert test['extra']==1 and test['brief'] and not test['wrist']


def test_recorded_completion_is_hard_limit():
    good = dict(ok=True,brief=True,wrist=True)
    gap = dict(ok=False,brief=True,wrist=True)
    live = [good]*4
    complete = [good,gap,good]
    timing,_ = check.plan(live,complete,False)
    assert timing==dict(cut=3,reason='terminal',limit=3)
    d,s = check.plan(live,complete)
    assert d==dict(cut=1,reason='desk',limit=3)
    assert not check.rescue([0,0,1,1,2],d,s)['deadline']
    assert check.rescue([0,0,2,1,2],d,s)['wrist']
    d,s = check.plan(live,[good,dict(gap,brief=False),good])
    assert not check.rescue([0,0,2,1,2],d,s)['brief']


def test_hold_all_axes_then_preserve_expiry():
    orig = [0]*5
    one,two = [0,1,2,3,-1],[1,3,4,7,-2]
    rec = dict(params=[0]*142,commands=[[orig,one,two,two]],length=3,lock=1)
    a,b,c = check.tapes(rec).tolist()
    assert a==[orig]*4
    assert b==[orig,one,one,one]
    assert c==rec['commands'][0]


def test_verified_prefixes_scores_and_pins():
    data = json.loads((check.ROOT/'results.json').read_bytes())
    pins = {}
    assert check.windows(pins)==data['clocks']
    for k,v in data['pins'].items():
        if ':' not in k:
            assert sha256(Path(k).read_bytes()).hexdigest()==v
        else:
            assert pins[k]==v
    for key,value in data['results'].items():
        rows = value['rows']
        assert len(rows)==32 and len(set(r['seed'] for r in rows))==32
        assert value['audit']['branches']==96 and value['audit']['worst']<1.e-7
        assert value['summary']==check.summarize(rows,data['clocks'])
        for r in rows:
            assert len(r['scores'])==r['active']+1
            for name in data['clocks']:
                assert r['table'][name]['cut']<=r['coverage'][name]['cut']<=r['native']['cut']


def test_nonmonotonic_prefix_requires_first_feasible_recovery():
    good = dict(ok=True,brief=True,wrist=True)
    gap = dict(ok=False,brief=True,wrist=True)
    d,s = check.plan([good]*6,[good,gap,gap,gap])
    trial = check.rescue([0,2,2,3,2,2,3],d,s)
    assert trial==dict(deadline=True,brief=True,wrist=True,extra=2,unsupported=2)
