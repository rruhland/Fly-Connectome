import hashlib
import json
import pytest
from scripts.continual.portable_trial_pins import publish


def test_check_all_inputs_before_changes_and_follow_metadata_edges(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    a,b,c = [tmp_path/x for x in ('a','b','c')]
    a.write_bytes(b'test')
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    b.write_text(json.dumps(dict(score=0,pins={str(a):digest(a)})))
    c.write_text(json.dumps(dict(score=1,pins={'b':digest(b)})))
    a.write_bytes(b'tamper')
    with pytest.raises(ValueError):
        publish([c,b])
    assert str(a) in json.loads(b.read_text())['pins']
    a.write_bytes(b'test')
    assert publish([c,b])==2
    assert json.loads(c.read_text())==dict(score=1,pins={'b':digest(b)})
    assert publish([b,c])==0
