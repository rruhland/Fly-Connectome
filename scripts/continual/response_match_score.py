"""CL1246. Verify setup reassociation and subsequent movement and learning."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import response_match as run, setup_match_score as selection
from .response_match import ROOT, ROLES
from .body_cross_score import original,linear,paired,sim,earlier,blend,prior,first
from .setup_match import BASIC

SCRIPT = Path(run.__file__).with_suffix('.cjs')


def native(g):
    # At the same public setup prefix, check the exact control state after
    # associating the source. Subsequent control is the unmodified CL1242 policy.
    src = selection.run if not selection.run.alternate(g) else run.prior
    row = sim.play.read(src.path(g))[0]
    rows = [dict(u=t['issued'][1:4],q=t['encoder'][1:4]) for t in row['warm']]
    p = json.loads(run.arm.PRIOR.read_text())['broad']['P']
    bank = run.bank()
    code = """const {fit}=require('./scripts/continual/response_match.cjs');
const {Observer}=require('./scripts/continual/position_response.cjs');
const {rows,bank,p}=JSON.parse(require('fs').readFileSync(0,'utf8'));
const {choice,observer}=fit(rows,bank,p);
const old=new Observer({mean:bank.mean,P:p},false);
for(const {q,u} of rows){old.observe(q);old.accept(u);}
require('node:assert/strict').deepEqual(observer,old);
process.stdout.write(JSON.stringify(choice));"""
    result = json.loads(subprocess.check_output(['node','-e',code],text=True,input=json.dumps(
        dict(rows=rows,bank=bank,p=p))))
    assert result['best']=='mean'
    return result


def verify(g):
    start = process_time()
    raw = sim.play.read(run.path(g))
    src = selection.run if selection.run.alternate(g) else run.prior
    expected = sim.play.read(src.path(g))[:9]
    assert raw[0]['warm']==expected[0]['warm']
    source = prior.independently()['mean'].reshape(3,8)
    old = original.panel.continuous.dense
    def dense(history,arms):
        new = dict(arms['broad'],mean=source[[1,0,2]].ravel())
        return old(history,dict(arms,broad=new))
    with (patch.object(run.play.job.run,'alternate',lambda _:True),
          patch.multiple(original,run=run,ROLES=ROLES),
          patch.object(original.panel.continuous,'dense',dense),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    choices = json.loads((selection.ROOT/'results.json').read_text())['exchanged']['choices'][g]
    for k in ROLES:
        history = [r for r in raw if r['role']==k]
        decision = history[0]['association']
        assert decision['best']==choices['expanded']=='102'
        for key,v in choices['loss'].items():
            assert abs(v-decision['loss'][key])<1.e-12
        blend.check([dict(r,role='fresh') for r in history])
        assert not any(t['started'] for t in history[-1]['trace'])
        for r,s in zip(history,expected,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','angle','level','framing','release_z'))
    first(raw[:9],expected)
    return (*result[:-1],process_time()-start)


def contrast():
    path = ROOT/'results.json'
    d = json.loads(path.read_text())
    data = []
    for g in range(4):
        choice,sample = selection.session(g,selection.run if selection.run.alternate(g) else run.prior)
        assert choice['selected']=='wrong'
        raw = sim.play.read(run.path(g))
        for k in ROLES:
            sample['groups'][k] = d['groups'][k]
            sample['waits'][k] = d['waits'][k]
            sample['raw'][k] = [r for r in raw if r['role']==k]
        data.append(sample)
    d['native'] = [native(g) for g in range(4)]
    d['crossed'] = selection.assess(data,[{k:k for k in (*ROLES,*BASIC)}]*4,'matched')
    path.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['crossed']['scores'])


def main():
    parent = selection.run.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),SCRIPT,ROOT/'PROTOCOL.md',selection.ROOT/'results.json',
             Path(selection.__file__),Path(run.setup_match.__file__),parent,
             *map(Path,json.loads(parent.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,{},'blend')
    contrast()


if __name__=='__main__':
    main()
