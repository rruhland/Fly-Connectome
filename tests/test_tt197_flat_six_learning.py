"""Verify registration, immutable station and initial paired docket."""

import numpy as np

from scripts.experimental import tt197_flat_six_learning as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_registration_only_changes_current_x_and_never_mutates_inputs():
    x=np.array([.14,-1.1,1.03,.20,-3.8,.6,1.,2.,3.,4.,5.])
    prior=x.copy(); fitted=t.local_x(x)
    assert np.allclose(fitted[0],.08)
    assert np.array_equal(fitted[1:],x[1:]) and np.array_equal(x,prior)
    assert t.local_x(None) is None


def test_survey_identifies_exact_supported_two_root_translation():
    a=_read(t.SURVEY); p=_read(t.PLAN)
    assert a['protocol']==_hash(t.PLAN) and a['no_actual_points']
    assert a['exact_x_translation_only'] and a['installed_ready_shift_m'] < .0012
    assert len(a['checked_exact_unchanged']) >= 24
    c,m=(a['bodies'][k] for k in ('center','mounted'))
    assert c['support']['safe'] and m['support']['safe']
    for key in ('near_base','clamp'):
        assert np.allclose(np.array(m[key])-c[key],[.06,0,0],rtol=0,atol=2e-15)
    assert all(a['bodies'][k]['ready']==p['ready'][k] for k in ('center','mounted'))
    assert all(a['bodies'][k]['protocol']=='random' for k in ('center','mounted'))


def test_full_original_roster_uses_two_contiguous_blocks_and_excludes_commissioning_donors():
    p=_read(t.PLAN)
    assert p['candidate_blocks']==[12,24]
    assert p['cards']==_read(t.SOURCE24)['cards'][:24]
    ids={r['id'] for r in p['cards']}
    assert len(ids)==24 and not ids & set(t.installation.IDS)
    assert p['files'][str(t.START_BANK)]==_hash(t.START_BANK)
