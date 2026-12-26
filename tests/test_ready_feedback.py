from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.continual import ready_feedback as core, ready_feedback_score as score
from scripts.continual import ready_lag, rise_play_score as check, pair_lift


def examples():
    return [json.loads(p.read_text()) for p in sorted((score.ROOT/'example').glob('*.json'))]


def test_observed_memory_and_early_proposals():
    a,b = examples()
    session = core.Replay()
    first = session.drop(a)
    assert first['prior']==.55 and first['lesson']>.55
    second = session.drop(b)
    assert second['prior']>.55 and second['prior']!=core.Replay().drop(b)['prior']
    assert all(max(map(abs,p['delta']))<=8 for p in first['proposals']+second['proposals'])
    assert session.drop({'version':3,'active':None})['state']=='inactive'
    with pytest.raises(ValueError):
        session.drop(b)
    # Remove all later observations and commands. No lesson can have been earned yet.
    end = a['active']+.10001
    prefix = deepcopy(a)
    prefix['exchanges'] = [e for e in a['exchanges'] if e['sampled']<=end]
    for key in ('marks','samples'):
        prefix[key] = [x for x,t in zip(a[key],a['samples']) if t['sampled']<=end]
    prefix['onset']['wrist'] = a['onset']['wrist'][:len(prefix['marks'])]
    early = core.Replay().drop(prefix)
    assert early['forecast_ms']==first['forecast_ms']
    assert early['lesson'] is None
    assert early['proposals']==[p for p in first['proposals'] if p['ms']<100.01]


@pytest.mark.parametrize('kind',['clock','future','demo','invalid','reference','survey'])
def test_malformed_records_do_not_teach(kind):
    a,b = examples()
    if kind=='clock':
        del a['onset']
    elif kind=='future':
        a['samples'][0]['stamp'] = a['active']+5
    elif kind=='demo':
        a['summary']['demo'] = True
    elif kind=='invalid':
        a['exchanges'][-1]['q'][1] = float('nan')
    elif kind=='reference':
        a['exchanges'][-1]['ref'][1] += .05
    else:
        del a['survey']
    session = core.Replay()
    with pytest.raises(ValueError):
        session.drop(a)
    assert session.end is None and len(session.memory.values)==1


def test_missing_wrist():
    a,_ = examples()
    a['onset']['wrist'] = [None]*len(a['samples'])
    r = core.Replay().drop(a)
    assert r['state']=='no forecast' and not r['proposals'] and r['lesson'] is None


def test_portable_batch(tmp_path):
    with ZipFile(score.ROOT/'ready-feedback.zip') as bundle:
        bundle.extractall(tmp_path)
    folder = tmp_path/'ready-feedback'
    out = subprocess.check_output([sys.executable,'-S','ready_feedback.py','example','--json'],cwd=folder)
    session = core.Replay()
    assert json.loads(out)['rows']==[session.drop(d) for d in examples()]
    for file in ('model.json','ready_feedback.py'):
        source = core.MODEL if file=='model.json' else Path(core.__file__)
        assert (folder/file).read_bytes()==source.read_bytes()


def test_numeric_port_and_carry():
    assert json.loads(core.MODEL.read_text())==score.export()
    checked = 0
    for r in score.panel.read(1296):
        if r['role']!='online':
            continue
        if not r['offer']:
            session = core.Replay(delay_ms=r['delay_ms'])
        result = session.drop(score.convert(r))
        row = score.compare(r,result)
        if row.get('timing') is not None:
            assert row['timing']<1.
        assert row['full']==row['available']==row['matches']
        checked += row['full']
    assert checked==143


def test_lag_is_retrospective():
    a,b = examples()
    h = ready_lag.History()
    first = h.observe(a)
    assert first['last']==40 and first['measurement']['ms']!=40
    second = h.observe(b)
    assert second['last']==first['measurement']['ms']
    assert first['feedback']==core.Replay().drop(a)


def test_rise_corrections_and_constraints():
    for g in range(4):
        rows = check.sim.play.read(check.run.path(g))
        check.commands(rows,g,dict(w=check.run.weights(),training=[]))
    rng = np.random.default_rng(1300)
    o = np.array([-18,8,16,-1,0])
    u = pair_lift.viable(np.zeros((30,5)),o,25,rng.normal(0,20,(96,30,5)))
    v = np.diff(u,axis=1,prepend=np.broadcast_to(o,(len(u),1,5)))
    assert np.abs(v).max()<=8 and np.abs(np.diff(v,axis=1)).max()<=8
    assert np.abs(u-o).max()<=34 and np.abs(u).max()<=34 and not v[:,25:].any()
