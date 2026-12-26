from pathlib import Path

import numpy as np

from scripts.continual import signed_response_archive as archive


ROOT = Path('artifacts/cl1558_crossing_games')


def test_roster_and_verified_games():
    allocation = archive.read(Path('artifacts/tt2431_cl1558_roster/allocation.json'))
    deck = allocation['deck']
    assert len(deck['assessment'])==8 and len(set(deck['fingerprints'].values()))==24
    data = archive.read(ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    for i,name in enumerate(('unchanged','toward')):
        series = archive.read(ROOT/name/f'live-{i}.json.gz')['games']
        proofs = archive.read(ROOT/name/f'replay-{i}.json')['proofs']
        for g,p,card in zip(series,proofs,deck['assessment'],strict=True):
            assert g['points'][0]['card']==card
            assert g['returns']==p[-1]['count']['closing']
            assert g['complete'] and p[-1]['count']['own_received_fault']
        assert data['stats'][i]['scores']==[g['returns'] for g in series]


def test_first_difference_has_identical_history():
    data = archive.read(ROOT/'results.json')
    a,b = [archive.read(ROOT/name/f'live-{i}.json.gz')['games']
           for i,name in enumerate(('unchanged','toward'))]
    assert len(data['edits'])==10 and data['comparison']['total']==-1
    for left,right,row in zip(a,b,data['comparison']['rows'],strict=True):
        p,q = left['points'][0],right['points'][0]
        if 'read' not in row:
            assert p['actions']==q['actions']
            continue
        r = right['requests'][row['leg']]
        k = r['tick']+row['read']
        assert p['obs'][:k+1]==q['obs'][:k+1]
        assert p['actions'][:k]==q['actions'][:k] and p['actions'][k]!=q['actions'][k]
        if row['direct']:
            center = r['revision']['center']
            assert row['read']==center['at']>4
            assert k+9<=r.get('recovery',len(q['actions']))
            before = np.array(p['actions'])[k:k+9,:5]
            after = np.array(q['actions'])[k:k+9,:5]
            np.testing.assert_array_equal(after,np.clip(before+np.array(center['edit'])[:9],-.8,.8))
        else:
            assert row['read']==4 and r['revision']['changed']
