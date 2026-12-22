from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_issued import Issued


def memory():
    model = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.zeros((8,8,8)),rhs=np.zeros((8,8)))
    return Issued(SimpleNamespace(model=model))


def test_issued_evidence_only():
    learn = memory()
    ref = np.zeros(5)
    learn.observe(0,ref,ref)
    with pytest.raises(RuntimeError):
        learn.observe(2,ref,ref)
    learn.acknowledge(np.full(5,.008))
    assert learn.model.n == 0
    learn.observe(2,ref,np.full(5,.008))
    assert learn.model.n == 5
    assert learn.model.rhs[1,0] == pytest.approx(5*.05*.1)
    assert not np.any(learn.model.gram[::2])
    learn.acknowledge(np.full(5,.008))
    with pytest.raises(ValueError):
        learn.observe(4,ref,ref)
    assert learn.model.n == 5
    assert learner_empty(learn)


def learner_empty(learn):
    return not learn.history and learn.expected is None


def test_order():
    learn = memory()
    with pytest.raises(RuntimeError):
        learn.acknowledge(np.zeros(5))
    learn.observe(0,np.zeros(5),np.zeros(5))
    learn.reset()
    assert learner_empty(learn)
    assert learn.model.n == 0
