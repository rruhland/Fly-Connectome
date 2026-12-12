import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path('artifacts/tt1485_wrist_transfer')
PLAN = json.loads((ROOT/'protocol.json').read_text())
SUMMARY = json.loads((ROOT/'summary.json').read_text())


def test_measured_release_deduplication():
    deck = PLAN['deck']
    assert len(deck['assessment']) == 8
    assert len(set(deck['fingerprints'].values())) == 24
    for name in ('tt1054_wrist_streaks', 'tt1170_shared_streaks', 'tt1290_oblique_streaks'):
        old = json.loads((ROOT.parent/name/'protocol.json').read_text())['deck']
        assert set(old['fingerprints'].values()).isdisjoint(deck['fingerprints'].values())


def test_direct_scores_and_matched_commands():
    def read(k, i):
        raw = (ROOT/f'{k}-{i:02}.json.gz').read_bytes()
        assert sha256(raw).hexdigest() == SUMMARY['live'][k]['hashes'][i]
        game = json.loads(gzip.decompress(raw))
        assert game['protocol'] == SUMMARY['protocol']
        assert game['points'][0]['card'] == PLAN['deck']['assessment'][i]
        total = 0
        for pt in game['points']:
            awards = [e['side'] for e in pt['events'] if e['kind'] == 'legal_return']
            assert all(v == (-1)**j for j,v in enumerate(awards))
            total += len(awards[2::2])
        assert total == game['returns'] == SUMMARY['live'][k]['scores'][i]
        assert (total == 2) == (game['points'][-1]['reason'] == 'cap')
        return [pt['actions'] for pt in game['points']]

    commands = [[read(k,i) for k in PLAN['roles']] for i in range(8)]
    assert all(a == c for a,b,c in commands)
    assert sum(b != c for a,b,c in commands) == 1


def test_expired_output_and_evidence():
    raw = (ROOT.parent/'tt1486_wrist_witness/evidence.json.gz').read_bytes()
    assert sha256(raw).hexdigest() == SUMMARY['witness']
    data = json.loads(gzip.decompress(raw))
    assert [g['source'] for g in data['games']] == SUMMARY['live']['retained']['hashes']
    assert sum(len(p['stock']) for g in data['games'] for p in g['points']) == 1572
    rows = SUMMARY['expired_incoming']['available']
    assert [rows[k]['estimates'] for k in PLAN['roles']] == [0,14,0]
    assert all(e['age']/60 > .145 for game in SUMMARY['matched'] for e in game['edits'])


if __name__ == '__main__':
    test_measured_release_deduplication()
    test_direct_scores_and_matched_commands()
    test_expired_output_and_evidence()
    print('3 checks passed')
