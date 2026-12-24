import json

from scripts.continual import early_rise as study


def test_causal_forecasts_match_saved():
    report=json.loads((study.ROOT/'results.json').read_text())
    assert report==study.evaluate()
    for i in range(4):
        for r in study.study.play.read(study.study.ROOT/f'part-{i}.json.gz'):
            stream=list(study.public(r))
            predictions=study.detect(stream)
            for at in set(x['at'] for x in predictions.values()):
                assert study.detect(x for x in stream if x[0]<=at)=={
                    k:v for k,v in predictions.items() if v['at']<=at}


def test_missing_invalid_and_gap():
    cue={'time':1.1}
    sample=lambda t,v:{'t':t,'z':.01,'vz':v}
    assert study.detect([(.1,None,[sample(.6,1)])])=={}
    gap=[(.1,cue,[sample(.6,-1),None]),(.2,cue,[sample(.7,.15)])]
    assert list(study.detect(gap))==['cue']
    pred=study.detect(gap+[(.24,cue,[sample(.74,.15)])])
    assert pred['two']['time'] is None and pred['one']['time'] is None
