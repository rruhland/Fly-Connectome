import json
import numpy as np
from scripts.continual import common_opening_score as branch


def test_branch_separates_ambiguity_and_information():
    v = np.array([[[1,5],[-1,-1]],[[2,-1],[6,7]]],float)
    a = branch.paired(v)
    assert a['baseline']==a['common']==1
    assert a['active']==a['late']==2
    assert a['separate']==5
    assert a['opening']==0 and a['after']==[1,0]
    # Different shots can be reached with no shared prefix.
    v[1,0,0]=-1
    assert branch.paired(v)['active']==-1


def test_mark_timing_does_not_invent_a_new_read():
    def row(*vz,stop=False):
        return dict(started=True,stopped=stop,obs=dict(samples=[dict(vz=v) for v in vz]))
    assert branch.splits([row(-2),row(.1,.29,.2)])==(1,1)
    assert branch.splits([row(-2),row(.3),row(.31,stop=True)])==(1,None)
    assert branch.splits([row(.5),row(1.)])==(None,None)


def test_common_witness_shares_all_early_commands_and_respects_expiry():
    records = json.loads((branch.ROOT/'prefix.json').read_text())['rows']
    result = json.loads((branch.ROOT/'table.json').read_text())
    row = next(r for r in records if r['seed']==142028)
    entry = next(r for r in result['rows'] if r['seed']==row['seed'])
    u = branch.family(row,entry['second'])
    np.testing.assert_array_equal(u[0,0],row['commands'][0])
    i,j = entry['cases']['second']['robust']['common_index']
    w = u[i,j]
    assert (w[:row['lock']]==u[0,0,:row['lock']]).all()
    assert (w[row['length']:]==w[row['length']-1]).all()
    assert (u[i,:,:entry['second']]==w[:entry['second']]).all()
    assert np.max(abs(np.diff(w,axis=0)))<=8


def test_all_starts_included_in_audit_even_when_marks_missing():
    audit = json.loads((branch.ROOT/'audit.json').read_text())
    for k,v in audit['details'].items():
        assert len(v['rows'])==(8 if k=='table' else 32)
        assert sum(r['n']==1 for r in v['rows'])==1
        assert all(r['separate_mm']<=r['common_mm']<=r['initial_mm'] for r in v['rows'])
