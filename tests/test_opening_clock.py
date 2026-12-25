import subprocess

from scripts.continual import opening_clock_score as study


def test_only_initial_fits_are_shifted():
    subprocess.run(['node','-e',"""
const {approach}=require("./scripts/continual/opening_clock.cjs");
const assert=require("node:assert/strict");
const e={count:0,observe:(now,q,v)=>v?.time};
approach(e,()=>.060);
assert.equal(e.observe(1,[],null),undefined);
assert.ok(Math.abs(e.observe(1,[],{time:1})-.99)<1e-9);
e.open={};
assert.equal(e.observe(1,[],{time:1}),1);
e.open=null;
e.count=1;
assert.equal(e.observe(1,[],{time:1}),1);
"""],check=True)


def test_rebuild_opening_comparison():
    old = study.load(study.run.ROOT/'results.json',set())
    d = study.load(study.ROOT/'results.json',set())
    v = study.grade(d['groups'],d['waits'],d['motion'],old['changes']['triple']['gains'])
    assert all(d[k]==x for k,x in v.items())
    assert len(d['differences'])==48 and not d['explained']
