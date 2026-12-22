import numpy as np
import pytest

from scripts.continual.bounce_probe import StreamResponse, examples, score


def session(k=2):
    rng = np.random.default_rng(431)
    changes = rng.choice([-.004, .004], 72)
    ref, q = np.zeros(5), np.zeros(5)
    rows = []
    for i, dx in enumerate(changes):
        start = i/30
        target = ref.copy()
        target[3] += dx
        rows.append(dict(start=start, sampled=start+.002, before_write=start+.003, ack=start+.005,
                         q=q.tolist(), ref=ref.tolist(), issued=target.tolist(),
                         late=False, request=[0]*5))
        ref = target
        if i >= k:
            q[3] += changes[i-k]
    return dict(demo=True, exchanges=rows, axis="wrist_flex")


def test_causal_achieved_movement():
    data = session()
    memory = StreamResponse()
    result = score(data, memory)
    assert result["association"]["extra_intervals"] == 2
    assert result["scored"] == 22
    assert result["mae_deg"]["online"] < .02
    assert result["mae_deg"]["still"] > .2
    assert memory.n == 0
    assert score(data, memory, [session(1)])["previous_pairs"] == 71
    with pytest.raises(ValueError):
        score(data, memory, [dict(session(),demo=False)])


def test_gaps_and_bad_feedback():
    data = session()
    rows = data["exchanges"]
    rows[21]["late"] = True
    rows[33]["ref"][0] += .1
    result = score(data, StreamResponse())
    assert result["dropped"] == 2 and result["association"] is None
    pairs = list(examples(rows))
    assert not pairs[21][0][:,1:].any()
    rows[3]["ack"] += 1.
    with pytest.raises(ValueError):
        list(examples(rows))
    assert score(dict(data, exchanges=rows[:2]),StreamResponse())["pairs"] == 1


def test_no_invented_lag_for_idle_arm():
    data = session()
    for row in data["exchanges"]:
        row["q"] = [0.]*5
    result = score(data,StreamResponse())
    assert result["association"] is None and result["mae_deg"]["still"] == 0
