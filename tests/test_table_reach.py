import json
import numpy as np

from scripts.continual import table_reach as old, inverse_response as trial


def test_transfer_screen_checks_each_actuator_order():
    d = json.loads((old.ROOT/'results.json').read_text())
    assert len(set(d['ids']))==12
    stats = old.grade(d['rows'],[dict(alternate=a) for a in d['alternate']])
    assert stats['passed'] and all(d[k]==v for k,v in stats.items())
    assert not stats['contrasts']['generic']['passed']
    assert stats['scores']['carry']['reversal']>stats['scores']['table']['reversal']


def test_inverse_readout_handles_an_exact_delay_and_gain():
    for lag in range(8):
        w = np.eye(8)[lag]*.75
        f = trial.inverse(w)
        np.testing.assert_allclose(np.convolve(w,f),np.eye(22)[7],atol=1.e-10)
    d = json.loads((trial.ROOT/'results.json').read_text())
    previous = json.loads((old.ROOT/'results.json').read_text())
    assert d['scores']['center']==previous['scores']['frozen']
    assert trial.screen(old.summarize(d['rows']))==d['checks']
    assert not d['passed'] and not d['checks']['reversal']
