from io import StringIO
import json

import pytest

from scripts.continual import ready_report as report


def sample():
    d = json.loads((report.future.PRIOR.parent/'sample-1.json').read_text())
    for s,m in zip(d['samples'],d['marks'],strict=True):
        dt = s['sampled']-d['active']
        m[1] = [320,150,20 if dt<0 else 30]
        m[2] = [300,200,15]
    return d


def test_early_enlargement_is_distinct_from_missing_observations():
    d = sample()
    tape,observed = report.native(d)
    r = report.describe(tape,observed,report.arm.Profile())
    assert r['frames']==len(r['enlarged'])>2
    assert r['missing']==[0,0,0]
    assert r['motion']['reset']==r['motion']['online']
    for s,m in zip(d['samples'],d['marks'],strict=True):
        if s['sampled']>=d['active']:
            m[1] = None
    a = report.describe(*report.native(d),report.arm.Profile())
    assert a['enlarged']==[] and a['missing']==[r['frames'],0,0]
    assert a['motion']==r['motion']


def test_reference_and_no_data_are_reported_separately():
    d = sample()
    for s,m in zip(d['samples'],d['marks'],strict=True):
        if s['sampled']<d['active']:
            m[1] = None
    a = report.describe(*report.native(d),report.arm.Profile())
    assert a['scaled']==0 and not a['missing'][0] and a['flight'] is None
    assert report.native(dict(d,active=None))==([],[])
    view = report.html([a],'<script>unknown</script>')
    assert '<script>' not in view and '<svg' in view and 'data:' not in view
    assert 'http' not in view


def test_loader_rejects_duplicate_drops_and_unmatched_exports(tmp_path):
    paths = [tmp_path/'private-a.json',tmp_path/'private-b.json']
    for p in paths:
        p.write_text(json.dumps(sample()))
    with pytest.raises(ValueError):
        list(report.records(tmp_path))
    paths[1].unlink()
    doc = report.html([report.describe(t,s,report.arm.Profile()) for t,s in report.records(tmp_path)],'Saved')
    assert 'private-a' not in doc and 'Frozen / Reset / Online' in doc
    motions = 'id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n1,0,0,0,0,0,0,0\n'
    with pytest.raises(ValueError):
        list(report.paired(StringIO('id\n2\n'),StringIO(motions)))
