import json

from scripts.continual import reacquire_drop_score as study


def test_prior_cue_does_not_authorize_later_release():
    z = dict(research=.15,history=[dict(lock=True,gate=dict(read=.12))])
    assert study.together(z,.1) is None
    assert study.together(z,.14)==.15
    assert study.together(z,.26) is None
    assert study.together(z,None) is None


def test_rearm_only_after_refusal():
    d = json.loads((study.ROOT/'results.json').read_bytes())
    assert len(d['rows'])==32
    for r in d['rows']:
        for mode,x in r['views'].items():
            a = x['attempts']
            assert len(a)<=2 and a[0]['cue']==r['ready']
            if len(a)>1:
                assert a[0]['outcome'] in ('rejected','timeout')
                assert a[0]['end']<a[1]['start']
            if x['at'] is not None:
                assert x['at']==r['times'][mode]
                assert a[-1]['start']<=a[-1]['locked']<=a[-1]['cue']<=x['at']
    assert study.report(d['rows'])==d['results']['all']
