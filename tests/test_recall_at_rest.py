"""Checks on saved public inputs, no simulation required."""
from copy import deepcopy
import json
import subprocess

import pytest

from scripts.continual import recall_at_rest as job, recall_at_rest_score as score


def select(first,bank,mode):
    js = """
const {select}=require('./scripts/continual/recall_at_rest.cjs');
const x=JSON.parse(require('node:fs').readFileSync(0));
console.log(JSON.stringify(select(x.issued,x.encoder,x.memory)));
"""
    data = dict(issued=first['issued'],encoder=first['encoder'],memory=dict(bank,mode=mode))
    return json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(data),text=True))


@pytest.mark.parametrize('clock',job.CLOCKS)
def test_practice_uses_only_public_traces(clock):
    history,_ = score.certify_memory(clock)
    traces = []
    for g in range(4):
        row = job.read(job.donor(g,clock))[0]
        trace = [{'issued':t['issued'],'encoder':t['encoder'],'started':t['started'],
                  'obs':dict(now=t['obs']['now'],allowed=t['obs']['allowed'])} for t in row['trace']]
        traces.append(trace)
    assert job.bank(traces)==history
    with pytest.raises(ValueError,match='Repeated activation'):
        job.bank([traces[0],traces[0]])


@pytest.mark.parametrize('mode',job.MODES)
def test_first_read_and_replay(mode):
    history = job.memory('uniform')
    r = job.read(job.path(0,'uniform',mode))[0]
    actual = score.lookup(r['trace'],history,mode)
    assert select(r['trace'][0],history,mode)==actual
    assert score.rebuild(r,actual['body'])>0
    altered = deepcopy(r)
    next(t for t in altered['trace'] if t['choice'])['choice']['body'][0] += .01
    with pytest.raises(AssertionError):
        score.rebuild(altered,actual['body'])


def test_key_selects_the_value_instead_of_position():
    history = job.memory('uniform')
    first = job.read(job.path(2,'uniform','nearest'))[0]['trace'][0]
    before = select(first,history,'nearest')
    history['entries'].reverse()
    after = select(first,history,'nearest')
    assert before['body']==after['body'] and before['nearest']!=after['nearest']
    history['entries'][after['nearest']]['body'] = [0.,0.,0.]
    assert select(first,history,'nearest')['body']==[0.,0.,0.]
    assert select(first,history,'pooled')['body']==history['pooled']


def test_ready_guard_and_sensitivity():
    r = job.read(job.path(0,'uniform','nearest'))[0]
    history = job.memory('uniform')
    intervals = score.opening_range(r,history['entries'])
    assert intervals and intervals[0]['step']==intervals[0]['stored'][0]
    assert intervals[0]['lo']!=intervals[0]['hi']
    r['trace'][0]['obs']['allowed'] = True
    with pytest.raises(AssertionError):
        score.lookup(r['trace'],history,'nearest')
