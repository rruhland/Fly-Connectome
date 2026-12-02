import numpy as np

from scripts.experimental.tt387_on_policy_direct import Query


class Teacher:
    def __init__(self):
        self.notes = []
        self.tick = 7
        self.lease = 5
        self.best = np.vstack((np.ones(6), np.full(6, .7), np.zeros((19, 6))))

    def step(self, tick, eye, x, q, ref, base):
        self.notes.append({})
        return self.best[tick - self.tick]


class Raw:
    def get(self, x, q):
        return None, 0.


def test_teacher_label_uses_only_current_lease_and_never_returns_student_command():
    r = Query(Teacher(), Raw(), np.full(6, .1), -np.ones(6), np.ones(6), np.zeros(6))
    student = np.full(6, -.2)
    ref = np.full(6, .1)
    x = np.array([0, -.7, 1., 0, -3., 1.])
    key = np.arange(32)
    assert r(7, None, x, np.zeros(6), ref, student, key, -1) is None
    q = r.rows[0]
    assert np.allclose(q['actual_student_u'], -.2)
    assert np.allclose(q['label'][:5], .8)
    assert np.allclose(q['label'][5:], .26)
    assert r.count['stock_search_clocks'] == 1
    assert np.allclose(ref, .1)


def test_without_a_known_next_clock_label_holds_first_reached_reference():
    teacher = Teacher()
    teacher.lease = 1
    r = Query(teacher, Raw(), np.full(6, .1), -np.ones(6), np.ones(6), np.zeros(6))
    r(7, None, None, np.zeros(6), np.zeros(6), np.zeros(6), np.arange(32), -1)
    assert np.allclose(r.rows[0]['label'][5:], .08)
    assert not r.rows[0]['next_teacher_waypoint_known']
