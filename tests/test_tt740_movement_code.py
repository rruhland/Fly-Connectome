import numpy as np
from scripts.experimental import tt740_movement_code as T


def test_encoder_uses_precommand_state_and_full_held_suffix():
    h = [dict(q=[float(i)]*6,ref=[i+.1]*6) for i in range(21)]
    gain = np.tile(np.eye(5),(1,3))
    u = np.ones((17,6))*.5
    drive = T.encode(h,u,gain)
    np.testing.assert_allclose(drive[:17,2],np.arange(1,18)+1.6)
    np.testing.assert_allclose(drive[17:,3],np.arange(18,21)+1.1)


def test_low_frequency_blocks_preserve_constant_commands():
    y = np.ones((20,5))
    y[:10] *= -2.
    v = list(T.compress(y,(np.zeros(100),np.eye(100))))
    for code in v[3:]:
        np.testing.assert_allclose(code,y)
