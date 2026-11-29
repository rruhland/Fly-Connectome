import numpy as np

from scripts.experimental.tt132_sensor_action_recall import SequenceRecall


def test_recognizes_a_sequence_and_releases_immediately_on_sensor_disagreement():
    keys = np.zeros((10, 16))
    keys[:, 0] = np.arange(10) * 0.10
    requests = np.arange(60, dtype=float).reshape(10, 6)
    default = np.zeros(6)
    memory = SequenceRecall(keys, requests)
    # A visually similar late frame from a different shot cannot start a recall.
    assert memory.act(0, keys[9], default) is default
    assert memory.act(1, keys[0], default) is default
    assert memory.act(2, keys[1], default) is default
    np.testing.assert_array_equal(memory.act(3, keys[2], default), requests[2])
    assert memory.act(4, None, default) is default
    assert memory.act(5, keys[9], default) is default
