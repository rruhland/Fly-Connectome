"""CL1514. Learn a velocity-dependent optical correction from public chords."""
from dataclasses import dataclass
from math import sqrt
from statistics import mean


G = 9.81 / .020

# Each mark is (receipt in s, frame stamp in s, height in held radii).
Mark = tuple[float, float, float | None]


@dataclass(frozen=True)
class Model:
    scale: float = 1.
    skew: float = 0.  # Effective seconds per held radius.


@dataclass(frozen=True)
class Lesson:
    phase: str
    acceleration: float
    speed: float
    available: float

    @property
    def usable(self):
        return .1*G <= self.acceleration <= 3*G


def measure(phase, a, b, c):
    """A falling ball has negative speed and positive downward acceleration."""
    def slope(p, q):
        return (q[2] - p[2]) / (q[1] - p[1])
    u, v = slope(a, b), slope(b, c)
    return Lesson(phase, 2*(u-v)/(c[1]-a[1]), (u+v+slope(a, c))/3, c[0])


def clip(value, low, high):
    return min(high, max(low, value))


def fit(lessons, timing=True):
    """Ridge fit of cube-root curvature. The unit prior represents gravity."""
    a = c = y = 1.
    b = z = 0.
    for item in lessons:
        if not item.usable:
            continue
        x = -item.speed/40 if timing else 0.
        w = (item.acceleration/G)**(1/3)
        a += 1
        b += x
        c += x*x
        y += w
        z += x*w
    den = a*c-b*b
    intercept = (c*y-b*z)/den
    slope = (a*z-b*y)/den
    skew = slope/(40*intercept) if intercept > 0 else 0.
    return Model(clip(intercept**3, .5, 2.), clip(skew, -.004, .004))


def alternatives(history, current, phase):
    all_seen = [r for r in history + current if r.usable]
    phase_seen = [r for r in all_seen if r.phase == phase]
    signed = fit(all_seen)
    return dict(signed=signed, frozen=Model(), pooled=fit(all_seen, False),
                separate=fit(phase_seen, False),
                direct=Model(mean([1., *(r.acceleration/G for r in phase_seen)])),
                reverse=Model(signed.scale, -signed.skew), reset=fit(current),
                prior_only=fit(history),
                descent_only=fit(r for r in all_seen if r.phase == 'fall'))


@dataclass(frozen=True)
class Arc:
    stamp: float
    height: float
    velocity: float
    model: Model

    @classmethod
    def issue(cls, a, b, model):
        dt = b[1] - a[1] - model.skew*(b[2] - a[2])
        if dt <= 0:
            return None
        v = (b[2]-a[2])/dt - .5*G*model.scale*dt
        if 1+model.skew*v <= 0:
            return None
        return cls(b[1], b[2], v, model)

    def gap(self, stamp):
        # stamp advance = physical interval + skew * height change.
        dt = stamp - self.stamp
        u = 1 + self.model.skew*self.velocity
        discriminant = u*u - 2*self.model.skew*G*self.model.scale*dt
        if discriminant < 0:
            return None
        physical = 2*dt/(u+sqrt(discriminant))
        return self.height + physical*(self.velocity - .5*G*self.model.scale*physical)

    def when(self, height):
        if height >= self.height:
            return None
        g = G*self.model.scale
        speed = sqrt(self.velocity**2 + 2*g*(self.height-height))
        dt = (self.velocity + speed)/g
        if 1-self.model.skew*speed <= 0:
            return None
        return self.stamp + dt + self.model.skew*(height-self.height)


def decision(a, b, history, current, phase, level=None):
    if not 0 < b[1]-a[1] <= .085:
        return None
    if any(r.available > b[0] for r in current):
        raise ValueError('Lesson is not available at decision time')
    models = alternatives(history, current, phase)
    arcs = {}
    row = dict(source=[a, b], n_history=sum(r.usable for r in history),
               n_local=sum(r.usable for r in current), models={}, fallback=[])
    if level is not None:
        row.update(level=level, predicted={})
    for mode, model in models.items():
        row['models'][mode] = vars(model)
        arc = Arc.issue(a, b, model)
        if arc is None:
            row['fallback'].append(mode)
            arc = Arc.issue(a, b, Model())
        arcs[mode] = arc
        if level is not None:
            predicted = arc.when(level)
            if predicted is None and level < arc.height:
                predicted = Arc.issue(a, b, Model()).when(level)
                row['fallback'].append(mode)
            row['predicted'][mode] = predicted
    return row, arcs


def target(row, arcs, path):
    """Grade at the second subsequent frame, leaving missing labels missing."""
    if len(path) < 2 or path[1][2] is None:
        return None
    a, b = row['source']
    middle, c = path[:2]
    if not (0 < middle[1]-b[1] <= .085 and 0 < c[1]-middle[1] <= .085 and c[1] > b[0]):
        return None
    row.update(target=c, error={})
    for mode, arc in arcs.items():
        value = arc.gap(c[1])
        if value is None:
            row['fallback'].append(mode)
            value = arcs['frozen'].gap(c[1])
        row['error'][mode] = value - c[2]
    return c


def first_low(valid):
    for j in range(1, len(valid)-1):
        if valid[j][1][2] < min(3.8, valid[j-1][1][2], valid[j+1][1][2]):
            return j
    return None


def record(marks: list[Mark], history: list[Lesson]):
    """Return forecasts and new lessons, with learning ordered by target receipt."""
    rows = {}
    if not marks:
        return rows, []
    if any(a[0] > b[0] for a, b in zip(marks, marks[1:])) or any(t > r+1e-9 for r, t, _ in marks):
        raise ValueError('Expected frames in receipt order with nonfuture stamps')
    lessons = []
    prefix = [m for m in marks if m[0] <= 0 and m[2] is not None]
    if len(prefix) >= 2 and prefix[-1][0] == 0 and all(m[2] is not None for m in marks if m[0] == 0):
        choice = decision(*prefix[-2:], history, [], 'fall')
        if choice:
            rows['fall'], arcs = choice
            label = target(rows['fall'], arcs, [m for m in marks if m[0] > 0])
            if label:
                lessons.append(measure('fall', *prefix[-2:], label))
    valid = [(i, m) for i, m in enumerate(marks) if m[0] >= 0 and m[2] is not None]
    j = first_low(valid)
    if j is not None and j+2 < len(valid):
        low, a, b = (x[1] for x in valid[j:j+3])
        current = [item for item in lessons if item.available <= b[0]]
        choice = decision(a, b, history, current, 'rise', low[2])
        if choice:
            row, arcs = choice
            rows['rise'] = row
            label = target(row, arcs, marks[valid[j+2][0]+1:])
            if label:
                lessons.append(measure('rise', a, b, label))
            rest = valid[j:]
            k = first_low(rest)
            if k is not None:
                row['low'] = rest[k][1]
                row['confirmed'] = rest[k+1][1][0]
    for lesson in lessons:
        rows[lesson.phase]['lesson'] = dict(vars(lesson), usable=lesson.usable)
    return rows, lessons
