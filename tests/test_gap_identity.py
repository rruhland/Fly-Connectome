"""CL1651. Hidden endpoints stay out of predictions, including on repeated reads."""
from copy import deepcopy
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import pytest

from scripts.continual import gap_identity as learn, gap_identity_score as score


@pytest.fixture(scope='module')
def data():
    return score.load(score.ROOT/'events.json.gz')


def test_shift_challenge(data):
    assert len(data['gap'])==12 and len(data['natural'])==12 and len(data['masked'])==1217
    assert len(set(score.SHIFTS))==9 and score.SHIFTS[0]==(0,0)
    for rows in data.values():
        for row in rows:
            assert all(row['passes'][0]==flag for flag in row['passes'])
            for dx,dy in score.SHIFTS:
                x,y = row['actual']
                assert 0 < x+dx*row['radius'] < 640 and 0 < y+dy*row['radius'] < 480
    assert all(all(row['passes']) for row in data['gap'])


def test_actual_gap_events_and_turns(data):
    expected = []
    for g in range(4):
        block = json.loads((score.GAP/f'check-{g}.json').read_bytes())
        for r in block['rows']:
            expected.extend((r['seed'],e['stamp']) for e in r['events'])
    assert expected==[(r['seed'],r['stamp']) for r in data['gap']]
    assert {r['seed'] for r in data['gap'] if r['turn']}=={164211,164219,164231}


def test_no_current_or_hidden_side_leakage(data):
    for g in range(4):
        model = learn.Session()
        for r in score.load(score.GAP/f'gap-{g}.json.gz'):
            stream,_ = score.public(r)
            saved = [z for z in data['gap'] if z['seed']==r['seed']]
            for item in saved:
                i = item['side']
                prefix = list(stream[:i+1])
                for j in (i-1,i):
                    t,now,_,w,enc = prefix[j]
                    prefix[j] = t,now,[999.,1000.,20.],w,enc
                radius,predictions = deepcopy(model).offer(prefix)
                assert radius==item['radius']
                assert predictions[i]==item['prediction']
            model.offer(stream)


def test_masked_observation_and_clock(data):
    target = next(r for r in data['masked'] if r['prediction'].get('points',{}).get('carry')
                  and r['hidden_turn'] and r['offer']==0)
    p = Path('artifacts')/f"{score.archive.PANELS[target['panel']]}{target['group']}.json.gz"
    case = next(r for r in score.load(p) if r['seed']==target['seed'])
    stream,_ = score.public(case)
    i = target['side']
    altered = list(stream[:i+1])
    for j in (i-1,i):
        t,now,_,w,enc = altered[j]
        altered[j] = t,now,None,w,enc
    _,predictions = learn.Session().offer(altered)
    assert predictions[i]==target['prediction']
    t,now,b,w,enc = altered[-1]
    altered[-1] = t,now,b,dict(w,stamp=now+.01),enc
    with pytest.raises(ValueError,match='Unavailable'):
        learn.Session().offer(altered)


def test_prior_and_current_controls(data):
    for rows in data.values():
        for r in rows:
            p = r['prediction']
            if not p or 'carry' not in p['points']:
                continue
            assert p['prior']+p['reset']==p['carry']
            if r['offer']==0:
                assert p['prior']==0
                assert p['points']['reset']==p['points']['carry']
                assert p['points']['frozen']==p['points']['wrist']


def test_results_and_full_support(data):
    out = json.loads((score.ROOT/'results.json').read_bytes())
    for p,h in out['pins'].items():
        if ':' not in p:
            assert sha256(Path(p).read_bytes()).hexdigest()==h
    assert out['results']=={k:score.report(v) for k,v in data.items()}
    def passes(r,m):
        return dist(r['actual'],r['prediction']['points'][m])<=r['radius']
    common = [r for r in data['masked'] if 'carry' in r['prediction'].get('points',{})]
    assert len(common)==972
    assert sum(passes(r,'carry') and not passes(r,'reset') for r in common)==109
    assert sum(passes(r,'reset') and not passes(r,'carry') for r in common)==108


def test_reconstruct_optical_candidates(data):
    pytest.importorskip('cv2')
    assert score.compute()[0]==data


def test_nearest_among_all_four(data):
    from scripts.continual import gap_identity_ranks as ranking
    doc = json.loads((score.ROOT/'ranks.json').read_bytes())
    assert ranking.ranks(data)==doc['results']
    assert doc['results']['gap']['all']['closer_than_all']['wrist']==[4,9]
    assert doc['results']['masked']['all']['closer_than_all']['carry']==[381,668]
