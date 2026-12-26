import json
from pathlib import Path
import numpy as np
from scripts.continual import position_play_score as grade


def test_separate_replay_and_all_counters():
    record = json.loads((grade.ROOT/'results.json').read_bytes())
    assert grade.fit.src.pins([Path(k) for k in record['pins']])==record['pins']
    for name,panel in record['panels'].items():
        assert len(panel['proof'])==4
        for mode,s in panel['stats'].items():
            rows = [r for r in panel['rows'] if r['level'] is not None]
            assert [r[mode]['hits'] for r in rows]==s['runs']
            assert sum(x[mode][2] for x in panel['proof'])==sum(r[mode]['reads'] for r in rows)
            assert s['held']==0
            assert all(not r[mode]['invalid'] and not r[mode]['post_expiry'] for r in panel['rows'])


def test_body_alternatives_change_only_at_or_after_revision():
    for g in range(4):
        arms = {k:grade.source(g,'mixed',k,[])[0] for k in ('carry','fixed','reset')}
        assert arms['carry'][0]==arms['reset'][0]
        for r in arms['carry']:
            selection = [t for t in r['trace'] if t.get('position')]
            if selection:
                reference = selection[0]['choice']['body']
                for t in selection:
                    np.testing.assert_allclose(t['position']['body'],reference,atol=1.e-10,rtol=0.)
        for k in arms:
            queue = grade.decisions(arms[k],k)
            assert len(queue)>0
