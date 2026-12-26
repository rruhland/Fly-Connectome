import json
import subprocess

import numpy as np

from scripts.continual import middle_play, motion_lessons, movement_field_score as audit


def test_training_and_play_are_disjoint():
    source = {k for k,_ in motion_lessons.teachers()}
    for g in range(4):
        for (key,level,angle,j),*_ in middle_play.offers(g):
            assert key['seed'] not in source
            assert (level is None)==(j==8)
            assert angle==middle_play.ANGLES[g][int(3<=j<=5)]


def test_public_readout_and_scope():
    script = """
const assert=require('node:assert/strict');
const {point,increment}=require('./scripts/continual/movement_field.cjs');
const q=[0,0,0],cue={time:1.2,rise:1.3},e={open:cue,count:0,tick:60};
const read=()=>point(e,q,q,q,.56);
const second=read();
assert.equal(second[0],2);
e.count=1;e.cue=cue;e.ratio=.71;
const third=read();
assert.equal(third[0],3);
assert.ok(third.at(-1)>0 && second.at(-1)<0);
e.count=2;
assert.equal(read(),null);
e.cue=null;e.last={time:.9,incoming:-1.4};
assert.equal(read(),null);
console.log(JSON.stringify([second,third].map(x=>[x,increment(x,true),increment(x,false)])));
"""
    for x,weighted,ordinary in json.loads(subprocess.check_output(['node','-e',script])):
        for flag,y in [(True,weighted),(False,ordinary)]:
            np.testing.assert_allclose(audit.increment(x,flag),y,atol=1e-10)
            assert np.max(np.abs(y))<=8+1e-12
