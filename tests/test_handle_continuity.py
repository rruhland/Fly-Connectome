import json
from pathlib import Path

import numpy as np

from scripts.continual import handle_reach as motor, handle_reach_score as score
from scripts.continual.handle_continuity import stability, summarize


def test_three_variants_required_for_both_signs():
    wins = np.ones((2,2,3,4),bool)
    wins[0,0,1,0] = False
    wins[1,1,0,2] = False
    stats = stability(wins,[42,43])
    assert stats['both']==[1,2,1,2]
    assert stats['both_gains']==[0,1,1,1]
    assert stats['both_losses']==[0,0,1,0]
    assert list(stats['old_saves'])==['42']


def test_miss_report():
    rows = [dict(exact=76.1,observed=75.9),dict(exact=78,observed=78)]
    assert summarize(rows)['apparent_contact']==rows[:1]


def test_saved_trial():
    result = json.loads((motor.ROOT/'results.json').read_text())
    assert motor.pins(set(map(Path,result['pins'])))==result['pins']
    stats = {key:score.summarize(rows) for key,rows in result['rows'].items()}
    assert stats == result['stats']
    assert score.accepted(stats)==result['accepted']
