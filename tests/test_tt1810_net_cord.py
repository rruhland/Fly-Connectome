"""Check TT1810 replay coverage and distinguish native replies from previews."""
import gzip
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_net_cord_diagnostic():
    data = json.loads(Path('artifacts/tt1810_net_cord/summary.json').read_text())
    assert digest(Path('scripts/experimental/tt1810_net_cord.py')) == data['script']
    assert [r['launch'] for r in data['rows']] == [4415, 8721]
    for row in data['rows']:
        source = Path(row['source'])
        assert digest(source) == row['sha256']
        with gzip.open(source) as f:
            pt = next(p for p in json.load(f)['points'] if p['card']['id'] == row['launch'])
        assert row['baseline']['count']['legitimate_opponent_miss']
        assert pt['events'][row['matched_events']-1]['collider'] == 'table'
        assert pt['events'][row['matched_events']-2]['kind'] == 'legal_return'
        assert row['attempts'][-1]['verified'] <= 80
        if row['actual_certificate']:
            contact, separation, bounce, award = row['events']
            assert contact['kind'] == 'contact' and contact['side'] == -1
            assert separation['collider'] == 'rival_racket'
            assert bounce['kind'] == 'bounce' and bounce['side'] == 1
            assert award['kind'] == 'legal_return' and award['side'] == -1
            assert contact['step'] <= len(pt['actions'])
            assert row['actual_certificate']['inward_mps'] > 0
        else:
            assert row['events'][-1]['reason'] == 'second_bounce'
    assert all(row['actual_certificate'] for row in data['rows'])
