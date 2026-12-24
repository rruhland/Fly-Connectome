import json
from pathlib import Path
import subprocess
import numpy as np
from scripts.continual import reference_motion_score as score


def test_two_step_moments():
    code="""const m=require('./scripts/continual/reference_motion.cjs');
    console.log(JSON.stringify(m.build(2)))"""
    moments=json.loads(subprocess.check_output(['node','-e',code]))
    assert len(moments)==69
    for i,row in enumerate(moments):
        moves,weights=[],[]
        for j in range(max(0,i-8),min(69,i+9)):
            nexts=range(max(0,j-8),min(69,j+9))
            for k in nexts:
                moves.append((j-i,k-j))
                weights.append(1/len(nexts))
        np.testing.assert_allclose(row['mean'],np.average(moves,axis=0,weights=weights)*360/4096,atol=1e-10)
        np.testing.assert_allclose(row['cov'],np.cov(np.asarray(moves).T,aweights=weights,ddof=0)/24,atol=1e-10)


def test_results_and_starts():
    data=json.loads((score.study.ROOT/'results.json').read_text())
    groups=data['groups']
    for i in range(4):
        rows,path,digest=score.audit.part(i,score.study)
        assert data['hashes'][path]==digest
        for (key,role),r in zip(score.study.study.change.panel.plans(i,score.study),rows,strict=True):
            assert role==r['role'] and r['trace'][-1]['i']==59 and r['contacts'][-1]['time']<=2
            assert all(r[k]==v for k,v in key.items())
            if role=='gradual':
                ref=r
            score.audit.change(ref,r)
    for k,g in groups.items():
        assert len(g)==16
        assert all(data['scores'][k][f]==v for f,v in score.audit.summarize(g).items())
        if k!='gradual':
            assert data['effects'][k]['gradual']==score.audit.paired.contrast(g,groups['gradual'])
