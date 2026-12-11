import numpy as np
import pytest

from scripts.experimental.tt606_compression import N, SEGMENTS, compress


@pytest.mark.parametrize("lengths",SEGMENTS.values())
def test_preserves_reference_knots_and_gripper(lengths):
    tape = np.random.default_rng(606).uniform(-.8,.8,(N,6))
    result = compress(tape,lengths)
    assert np.max(np.abs(result))<=.8
    np.testing.assert_array_equal(tape[:,5],result[:,5])
    i = 0
    for size in lengths*(N//5):
        np.testing.assert_allclose(result[i:i+size].sum(0),tape[i:i+size].sum(0),atol=1e-14)
        np.testing.assert_allclose(result[i:i+size,:5],np.tile(result[i,:5],(size,1)))
        i += size
    if lengths==SEGMENTS["exact"]:
        np.testing.assert_array_equal(result,tape)


def test_invalid_control_rejected_before_averaging():
    tape = np.zeros((N,6))
    tape[2,0] = .81
    with pytest.raises(ValueError):
        compress(tape,(5,))
    with pytest.raises(ValueError):
        compress(tape[:5],(5,))
