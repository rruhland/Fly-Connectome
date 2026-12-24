import json
import math
from scripts.continual import rising_evidence as audit


def test_causal_forecasts_match_saved():
    d=audit.report()
    assert d==json.loads((audit.ROOT/'results.json').read_text())
    assert d['2']['chosen']=='velocity' and d['3']['chosen'] is None
    assert d['2']['scores']['all']['eligible']==72
    for hit in d.values():
        for r in hit['rows']:
            v=r['forecasts']
            if 'confirmed' in v and 'velocity' in v:
                assert v['velocity'][0]<v['confirmed'][0]


def test_known_parabolic_height_and_invalid_clock():
    cue=dict(time=1.,rise=audit.G/2)
    p=dict(t=.25+1/30,z=.026+audit.G*.25*.75/2)
    assert math.isclose(audit.from_height(p,cue),1.)
    assert audit.from_height(dict(p,t=0.),cue) is None
