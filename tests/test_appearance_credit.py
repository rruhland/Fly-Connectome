"""CL1800. Compare exact deletion and recency controls."""
import json

from scripts.continual import appearance_credit as audit


def test_deletion_and_restart():
    data = [json.loads((audit.study.ROOT/f'trial-{i}.json').read_bytes()) for i in range(28)]
    d = audit.evaluate(data)
    ref = json.loads((audit.ROOT/'results.json').read_bytes())
    assert ref['roles']==d['roles'] and ref['changes']==d['changes']
    assert not d['restored'] and d['wins']==[]
    assert all(d['roles']['restart']['retained'])
    assert not any(d['roles']['no_area']['retained'])
    assert sum(d['roles']['no_curve']['retained'])==1


def test_bank_size_and_order():
    obs = dict(key=[1.,1.,1.,20.])
    bank = [dict(i=i,key=[float(i),0.,0.,20.]) for i in range(17)]
    assert [v['i'] for v in audit.choose(obs,bank,'restart',17)]==[16]
    assert [v['i'] for v in audit.choose(obs,bank,'recent',17)]==[13,14,15,16]
    assert min(v['i'] for v in audit.choose(obs,bank,'no_initial',17))==8
    assert [v['i'] for v in audit.choose(obs,bank,'retrieve',17)]==[1,0,2,3]
