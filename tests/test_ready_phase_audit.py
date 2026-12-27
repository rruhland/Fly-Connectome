"""CL1836. Verify the portable reader, evidence boundaries and archived contrasts."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.continual import ready_phase_audit as audit, ready_phase_audit_score as score


def event(d):
    e, = audit.review(d)['events']
    return e


def test_scale_and_ages_preserve_observations():
    d = score.example()
    prior = deepcopy(d)
    frames, width = audit.parse(d)
    assert width == 80 and frames[0].radius is None
    assert frames[1].radius == pytest.approx(20.)
    e = event(d)
    assert d == prior and e['supported'] and e['approach']
    assert e['count'] == 2 and all(x['point'] for x in e['large'])
    assert e['span_ms'] == 100 and e['current_age_ms'] == 120
    assert e['prior_age_ms'] == pytest.approx(86.6667)
    assert e['wrist_r_s'] == pytest.approx(34.5)
    assert e['low']['wrist_skew_ms'] == 4
    assert e['span_up_m_s'] < 0 and not e['opposed']
    assert e['polls'] == ['table']*4
    assert audit.review(d)['phase_actions'] is None


def test_the_read_that_confirms_the_rise_is_required():
    full = score.example()
    d = deepcopy(full)
    score.drop_mark(d, 6)
    d['exchanges'].pop()
    assert event(d) == event(full)
    score.drop_mark(d, 5)
    d['exchanges'].pop()
    q = event(d)
    assert q['following'] is None and not q['supported']
    assert 'missing following mark' in q['reasons']


def test_opposed_recent_velocity_and_long_slope():
    d = score.example()
    d['marks'][3][1][1] = 312.
    d['samples'][3]['point'] = score.position(d, 3, 20.)
    e = event(d)
    assert e['opposed'] and e['span_up_m_s'] < 0 < e['adjacent_up_m_s']


@pytest.mark.parametrize('mode,issue', [
    ('held', 'flight continuity unverified'), ('reuse', 'repeated wrist'), ('absent', 'missing wrist')])
def test_wrist_and_relay_checks(mode, issue):
    d = score.altered(score.example(), 20., 4, mode)
    e = event(d)
    assert e['side_rise'] and not e['supported'] and issue in e['reasons']


@pytest.mark.parametrize('reason', ['future', 'processing', 'scale', 'duplicate', 'wrist',
                                     'mismatch', 'missing', 'demo', 'inactive', 'stereo', 'nan'])
def test_unsupported_logs(reason):
    d = score.example()
    if reason == 'future':
        d['samples'][4]['stamp'] = d['samples'][4]['sampled']+.001
    elif reason == 'processing':
        d['table_processing'][4][1] = d['samples'][4]['sampled']+.001
    elif reason == 'scale':
        d['samples'][4]['point'][2] += .001
    elif reason == 'duplicate':
        d['table_processing'].append(d['table_processing'][0])
    elif reason == 'wrist':
        d['onset']['wrist'][4][1] = d['samples'][4]['sampled']+.001
    elif reason == 'mismatch':
        d['onset']['wrist'][4] = d['onset']['wrist'][3]
    elif reason == 'missing':
        d['marks'].pop()
    elif reason == 'demo':
        d['summary']['demo'] = True
    elif reason == 'inactive':
        d['active'] = None
    elif reason == 'stereo':
        d['samples'][4]['point'][0] = .1
    elif reason == 'nan':
        d['marks'][4][1][0] = float('nan')
    with pytest.raises(audit.Unsupported):
        audit.review(d)


@pytest.mark.parametrize('missing', ['wrist_relay', 'table_processing'])
def test_optional_receipts_become_unknown(missing):
    d = score.example()
    del d[missing]
    e = event(d)
    assert e['side_rise'] and not e['supported']


def test_unknown_rows_and_interruption_are_not_recovery():
    d = score.example()
    del d['exchanges'][3]
    e = event(d)
    assert 'uncompleted' in e['polls'] and 'timing interruption' in e['polls']
    assert not e['supported']
    d = score.example()
    d['exchanges'][4]['verified_gap'] = {}
    assert not event(d)['supported']
    d = score.example()
    d['wrist_relay']['uses'] = [[d['samples'][4]['sampled'], d['onset']['wrist'][4][0]]]
    assert event(d)['low']['flight'] == 'wrist fallback' and not event(d)['supported']


def test_later_mark_in_confirming_batch_prevents_positive():
    d = score.example()
    # Three side observations can be consumed by the same control read.
    d['samples'][5]['sampled'] = d['samples'][6]['sampled']
    e = event(d)
    assert 'later exposure in same read' in e['reasons']
    assert not e['supported']


def test_log_action_is_distinct_from_observed_rise():
    d = score.example()
    d['stroke8'] = dict(profile='reactive8', phases=[])
    assert audit.review(d)['phase_actions'] == [] and event(d)['supported']
    d['stroke8']['phases'] = [[d['samples'][2]['sampled'], 'recover']]
    assert audit.review(d)['phase_actions'] == [[66.6667, 'recover']]


def test_coherent_substitute_passes_despite_fresh_wrist():
    d = score.example()
    substitute = score.altered(d, 20., 4, (2, 0, 1))
    assert event(d)['supported'] and event(substitute)['supported']


def test_local_only_reporting_and_skips(tmp_path):
    good = tmp_path/'1111111111111.json'
    d = score.example()
    d['summary']['extra'] = 'PRIVATE_DESCRIPTION'
    good.write_text(json.dumps(d))
    (tmp_path/'2222222222222.json').write_text('invalid')
    (tmp_path/'metadata.json').write_text('{}')
    before = {p:p.read_bytes() for p in tmp_path.iterdir()}
    cmd = [sys.executable, '-I', '-B', audit.__file__, str(tmp_path)]
    for args in ([], ['--json']):
        output = subprocess.check_output([*cmd, *args], text=True)
        assert all(retained not in output for retained in ('PRIVATE_DESCRIPTION', str(tmp_path), good.name))
        if args:
            summary = json.loads(output)
            assert (summary['files'], summary['supported'], summary['skipped']) == (2, 1, 1)
    assert {p:p.read_bytes() for p in tmp_path.iterdir()} == before
    link = tmp_path/'333.json'
    link.symlink_to(good)
    assert 'skipped' in audit.read(link)


def test_pinned_results_and_bundle():
    d = json.loads(gzip.decompress(score.DATA.read_bytes()))
    assert d['stats'] == score.summarise(d['rows'])
    assert len(d['rows']) == 68 and len(d['holds']) == 4
    assert sum(r['count'] for r in d['real']) == 12
    assert len(d['span']) == 16 and sum(r['wrist'] > 0 for r in d['span']) == 6
    assert d['stats']['double']['paired'] == 13 and d['stats']['first']['paired'] == 47
    for key in ('reuse', 'held', 'absent'):
        assert d['stats'][key]['paired'] == 0
    for name, expected in d['pins'].items():
        if not name.startswith(score.VERSION+':'):
            assert sha256(Path(name).read_bytes()).hexdigest() == expected
    score.bundle(False)
