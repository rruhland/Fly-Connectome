"""The same new installations, interrupted tracking and four body histories."""
import json

import pytest

from scripts.continual import gap_transfer_score as score
from scripts.continual import gap_transfer as trial


def report(g):
    return json.loads((trial.ROOT/f'check-{g}.json').read_bytes())


def test_register_and_collision_after_stop():
    late = []
    for g in range(4):
        checks = report(g)
        for k in trial.MODES:
            for r,s in zip(score.read(trial.path(g,k)),checks['rows'],strict=True):
                assert s['seed']==r['seed'] and s['kind']==trial.style(g,r['offer'])
                assert not s[k]['post_expiry']
                if s[k]['excluded_hits']:
                    late.append((s['seed'],k))
                    assert s[k]['hits']==0 and s[k]['raw_contacts']>s[k]['contacts']
                    assert r['contacts'][1]['time']>s[k]['expiry']/30
                    assert score.grade(r,set(),None)['hits']==0
    assert late==[(165205,'base'),(165219,'base'),(165223,'base')]


@pytest.mark.parametrize('k',trial.MODES)
def test_masks_and_endpoints_follow_received_images(k):
    for g in range(4):
        block = report(g)
        rows = score.read(trial.path(g,k))
        info = json.loads((trial.ROOT/f'cost-{k}-{g}.json').read_bytes())
        assert score.masks(rows,info['log'],g)==block['proof'][k]['removed']
        assert [score.validate(r,k!='base') for r in rows]==[v['events'][k] for v in block['rows']]
        assert bool(block['proof'][k]['session_updates'])==(k!='fixed')
        assert bool(block['proof'][k]['last_profile_updates'])==(k in ('base','carry'))
        assert all(not s[k]['excess'] and not s[k]['invalid'] for s in block['rows'])


def test_controls_by_offer_and_history():
    final = json.loads((trial.ROOT/'results.json').read_bytes())
    rows = [r for g in range(4) for r in report(g)['rows']]
    for name,s in final['contrasts'].items():
        assert json.loads(json.dumps(
            score.contrast(rows,*name.split('-'))))==s
    assert sum(r['kind']=='flicker' for r in rows)==12
    for g in range(4):
        starts = [score.read(trial.path(g,k))[0] for k in ('reset','carry')]
        assert [r['issued'] for r in starts[0]['trace']]==[r['issued'] for r in starts[1]['trace']]


def test_first_drop_figure_and_public_record():
    from xml.etree import ElementTree

    from scripts.continual import gap_transfer_desk as desk, gap_transfer_plot as plot

    svg = plot.figure()
    assert svg==(trial.ROOT/'recovery.svg').read_text()
    assert ElementTree.fromstring(svg).tag.endswith('svg')
    assert desk.replay()==json.loads((trial.ROOT/'desk.json').read_bytes())
