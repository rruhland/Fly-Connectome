import numpy as np
from scripts.continual import first_return_speed as s


def test_transport_is_applied_before_mechanics():
    u = np.arange(20).reshape(4, 5)
    np.testing.assert_array_equal(s.delay(u)[1:], u[:-1])
    np.testing.assert_array_equal(s.delay(u)[0], np.zeros(5))


def test_only_response_order_changes():
    a = np.arange(142)
    b = s.switch(a)
    np.testing.assert_array_equal(b[31:40], a[40:49])
    np.testing.assert_array_equal(b[49:], a[49:])
    np.testing.assert_array_equal(a, s.switch(b))


def test_projection_uses_previous_read_and_forward_normal():
    class Arm:
        def pose(self, x):
            return np.column_stack((x[:, :3], np.tile([0, -1., 0], (len(x), 1))))
    a = np.zeros((17, 5))
    a[8, 1] = 1
    result = s.target(Arm(), np.zeros(5), a)
    np.testing.assert_allclose(result["speed"], 30000 * np.pi/180)
    np.testing.assert_allclose(result["center"], np.zeros(3))
