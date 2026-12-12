"""Check the five live starts and twelve independent native controls."""
import hashlib
import json
from pathlib import Path

REPORT = Path('artifacts/tt1853_net_audit/summary.json')


def test_provenance_and_controls():
    result = json.loads(REPORT.read_text())
    for file, digest in result['pins'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest
    assert result['native_controls'] == dict(commands=3899, contacts=70, answers=25)
    assert [r['launch'] for r in result['rows'] if r['unchanged']] == [14716, 7346, 14193]
    assert result['changed']['switches']['multiple'] == [11, 14]
    assert result['changed']['coverage']['grid']['offered'] == 15
    assert result['changed']['coverage']['grid']['qualified'] == 0


def test_recovered_clips():
    result = json.loads(REPORT.read_text())
    changed = [r for r in result['rows'] if not r['unchanged']]
    assert [r['launch'] for r in changed] == [4415, 8721]
    for r in changed:
        assert r['contact_step'] <= r['first_changed_command_zero_based']
        assert 0 < r['net_forecast'][2] < .205
        assert 0 < r['qualified'] <= r['verified'] <= 80
        assert r['actual_certificate']['inward_mps'] > 0
        assert r['native_bounce'][1] < 0
        assert r['player_contact'] and not r['player_return']
        assert r['prior'] == r['changed'] + 1
    assert result['passed']
