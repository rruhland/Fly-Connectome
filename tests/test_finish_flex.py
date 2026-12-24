import json
from hashlib import sha256

from scripts.continual import finish_flex as study


def test_flex_prefix_and_completions():
    previous=json.loads((study.study.ROOT/'results.json').read_text())
    original,=study.pending(previous)
    path=study.ROOT/'75121-flex.json.gz'
    data=json.loads((study.ROOT/'results.json').read_text())
    assert data['hashes'][str(path)]==sha256(path.read_bytes()).hexdigest()
    tail=study.study.motor.play.read(path)
    r=study.old.base.join(original,tail)
    assert study.old.complete.compare(original,r)==tail
    g=study.old.base.metrics(r)
    assert g==data['record'] and study.old.describe(g)==data['extension']
    for k,s in data['scores'].items():
        assert s['n']==sum(s['ends'].values())==24
        if k.startswith('repeat'):
            assert previous['scores'][k]==s
