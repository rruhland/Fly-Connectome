from copy import deepcopy
import gzip
import json
import subprocess

import numpy as np

from scripts.continual import cue_lessons as learning,fourth_margin as frontier


def test_delay_examples_are_causal_and_require_later_evidence():
    with gzip.open(learning.BASE/'part-0.json.gz') as f:
        r = next(r for r in json.load(f) if r['seed']==122704 and r['role']=='fresh')
    v = next(learning.lessons(r))
    j,k = v['j'],v['at']
    before = deepcopy(r['trace'][:j+1])
    before[-1]['issued'] = [888]*5
    assert learning.features(before,j,r['prefix']['origin'])==v['x']
    assert not list(learning.lessons(dict(r,trace=r['trace'][:k])))
    rebuilt = dict(trace=r['trace'][:k+1],prefix=r['prefix'])
    assert list(learning.lessons(rebuilt))==[v]
    assert k>j and r['trace'][k]['effect']['label']


def test_recursive_timing_matches_refit_without_affecting_other_instances():
    script = """
const {Memory}=require('./scripts/continual/cue_play.cjs');
const x=Array.from({length:19},(_,j)=>Math.sin(j+1));
const a=new Memory('continual'),b=new Memory('retained');
for(let i=0;i<5;i++){a.learn(x,42);b.learn(x,42);}
console.log(JSON.stringify({x,w:a.w,b:b.w,n:a.seen,unchanged:b.seen}));
"""
    out = json.loads(subprocess.check_output(['node','-e',script]))
    model = json.loads(learning.FIT.read_text())['motor']
    gram = np.linalg.inv(model['inverse'])
    x = np.array(out['x'])
    w = np.linalg.solve(gram+5*np.outer(x,x),gram@model['w']+5*x*42)
    np.testing.assert_allclose(w,out['w'],atol=1.e-10)
    assert out['b']==model['w'] and out['n']==5 and out['unchanged']==0


def test_margin_constraints_and_contacts():
    data = json.loads((frontier.ROOT/'results.json').read_text())
    assert len(data['rows'])==13
    for r in data['rows']:
        assert r['actual']<r['minimum'] and not r['active']
        for s in r['stages'].values():
            assert s['lead']>0
            for k in ('smooth','aim','average'):
                v = s[k]['free']
                assert v is None or v<=s['average']['free']+1.e-6
                for choice in ('issued','hold'):
                    assert s[k][choice] is None or s[k][choice]<=v+1.e-6
            assert s['smooth']['free']<=s['raw']['free']+1.e-6


def test_transfer_and_new_setup_resets_are_independent():
    from scripts.continual import revision_audit as audit
    model = json.loads(learning.FIT.read_text())['optical']
    x = [1.,.2,-.6,.2,.2,1.]
    a,b,c = (audit.Fit(model,k) for k in ('continual','retained','cold'))
    previous = b.predict(x)
    assert c.predict(x)==0. and a.predict(x)==previous
    for f in (a,b,c):
        f.observe(x,50.)
    assert b.predict(x)==previous and a.predict(x)>previous and c.predict(x)>0.
    assert audit.Fit(model,'within').predict(x)==previous


def test_compact_transfer_roster_is_disjoint_from_development():
    from scripts.continual import compact_transfer as new,middle_play as old
    dev = {item[0][0]['seed'] for g in range(4) for item in old.offers(g)}
    seeds = set()
    for g in range(4):
        items = list(new.offers(g))
        for j,((key,level,angle,i),*_) in enumerate(items):
            assert key['seed'] not in dev and key['seed'] not in seeds
            seeds.add(key['seed'])
            assert j==i and (level is None)==(j==8)
            assert level==new.level(g,j)
            assert angle==new.ANGLES[g][int(3<=j<=5)]
    assert len(seeds)==36
