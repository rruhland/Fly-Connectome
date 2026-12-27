"""CL1703. Average vertical speed with freely changing impact position."""
from dataclasses import dataclass
import numpy as np

from . import arrival_skill_alternative as cycle
from .arrival_skill_alternative import END, TICK

PITCH = (1, 2, 3)
ROLL = (4,)
HISTORY = 10


def roll_lever(p):
    """Differentiate the CL1277 center height with respect to roll, metres/radian."""
    angle = p[1:4]+TICK*p[111:114]*p[31:58].reshape(3, 9)[:, -1]
    roll = p[4]+TICK*p[114]
    return np.cos(angle.sum())*(p[27]*np.cos(roll)-p[29]*np.sin(roll))


def roll_response(n):
    # At the end of read j, y[j] = .35 y[j-1] + .65 u[j].
    d = np.eye(n)-np.roll(np.eye(n), 1, axis=0)
    velocity = np.linalg.solve(.65*np.eye(n)+.35*d, .65*d)
    return (velocity[:, None, :]*(END > .21)[None, :, None]*30/.79).reshape(-1, n)


def center(p, n):
    raw = roll_lever(p)*TICK*roll_response(n)
    roll = raw+sum(cycle.flex(raw, mode) for mode in p[128:138].reshape(2, 5))
    return np.column_stack([cycle.delivery(p, n, "filtered"), roll])[:len(END)]


def polygon(sides):
    if sides < 4 or sides % 4:
        raise ValueError("Choose a multiple of four")
    a = (2*np.arange(sides)+1)*np.pi/sides
    return np.column_stack([np.cos(a), np.sin(a)])/np.cos(np.pi/sides)


@dataclass
class Envelope:
    a: object
    equality: object
    target: np.ndarray
    box: np.ndarray
    base: np.ndarray
    rotation: np.ndarray

    def upper(self, phase, radius):
        """Use sign-corrected duals plus a box bound on any stationarity residual."""
        from scipy.optimize import linprog
        objective = self.base[phase]+radius*self.rotation[phase]
        result = linprog(-objective, A_ub=self.a, b_ub=np.zeros(self.a.shape[0]),
                         A_eq=self.equality, b_eq=self.target, bounds=self.box, method="highs-ipm",
                         options={"dual_feasibility_tolerance":1.e-10})
        if not result.success:
            raise RuntimeError(result.message)
        y = np.minimum(result.ineqlin.marginals, 0.)
        z = result.eqlin.marginals
        residual = objective+self.a.T@y+self.equality.T@z
        support = np.max(self.box*residual[:, None], axis=1).sum()
        dual = -z@self.target+support
        gap = dual+result.fun
        if not -1.e-8 < gap < 1.e-5:
            raise ArithmeticError(f"Unexpected dual gap {gap}")
        return dual+1.e-8, gap


def build(p, n, centered, axes, vertices):
    """Occupation relaxation. Each block starts at the impact read (index 0)."""
    from scipy import sparse
    vertices = np.asarray(vertices, float)
    if axes not in (PITCH, ROLL, PITCH+ROLL) or vertices.shape != (len(vertices), 2) or n < 2:
        raise ValueError("Invalid group layout")
    history = HISTORY if 1 in axes else 2
    w = n+history
    width = len(axes)*w+1+int(4 in axes)
    basis = np.eye(width)
    mass = basis[-1]
    eq = [mass]
    inequalities = []
    base = np.zeros((len(END), width))
    rotation = np.zeros((2, len(END), width))
    for j, axis in enumerate(axes):
        block = basis[j*w:(j+1)*w]
        u = block[history:]
        lo = max(-34, -34-p[110+axis])
        hi = min(34, 34-p[110+axis])
        # Conditional values are weighted by frequency. Zero mass forces zeros.
        step = np.diff(block, axis=0)
        change = np.diff(step, axis=0)
        inequalities.extend([block-hi*mass, lo*mass-block,
                             step-8*mass, -step-8*mass, change-4*mass, -change-4*mass])
        eq.extend(block[:history]-block[-history:])
        base += centered[:, (axis-1)*n:axis*n]@u
        if axis == 4:
            initial = basis[-2]
            inequalities.extend([(initial-hi*mass)[None], (lo*mass-initial)[None]])
            state = initial
            for command in u:
                state = .35*state+.65*command
            eq.append(state-initial)
            rotation[1] = (END > .21)[:, None]*TICK*30/.79*.65*(u[0]-initial)
        else:
            gains = np.diff(p[31:58].reshape(3, 9)[axis-1], prepend=0.)
            # Last .04 read uses new command, previous .96 starts one read back.
            slow = gains @ step[history-2-np.arange(9)]
            fast = gains @ step[history-1-np.arange(9)]
            rotation[0] -= TICK*30*np.where((END <= .96)[:, None], slow, fast)

    count = len(vertices)
    a = sparse.kron(sparse.eye(count), sparse.csr_matrix(np.vstack(inequalities)), format="csr")
    equality = sparse.csr_matrix(np.tile(np.stack(eq), (1, count)))
    target = np.eye(len(eq))[0]
    box = np.tile([[-34., 34.]], (width, 1))
    box[-1] = [0., 1.]
    return Envelope(a, equality, target, np.tile(box, (count, 1)), np.tile(base, (1, count)),
                    np.hstack([x*rotation[0]+y*rotation[1] for x, y in vertices]))

def screen(p, n, centered):
    """Any repeating sequence has a legal mean block and bounded rotation."""
    from scipy import sparse
    from scipy.optimize import linprog
    origin = p[111:115]
    lo = np.repeat(np.maximum(-34-origin, -34), n)
    hi = np.repeat(np.minimum(34-origin, 34), n)
    box = np.column_stack([lo, hi])
    step = np.eye(n)-np.roll(np.eye(n), 1, axis=0)
    d = sparse.kron(sparse.eye(4), sparse.csr_matrix(step))
    matrix = sparse.vstack([d, -d, d@d, -(d@d)], format="csr")
    rhs = np.repeat([8, 8, 4, 4], 4*n)
    values, gaps = [], []
    for c in centered:
        fit = linprog(-c, A_ub=matrix, b_ub=rhs, bounds=box, method="highs",
                      options={"dual_feasibility_tolerance":1.e-10})
        if not fit.success:
            raise RuntimeError(fit.message)
        y = np.minimum(fit.ineqlin.marginals, 0.)
        residual = c+matrix.T@y
        dual = -y@rhs + np.max(box*residual[:, None], axis=1).sum()
        values.append(dual+1.e-8)
        gaps.append(dual+fit.fun)
    assert min(gaps) >= -1.e-8 and max(gaps) < 1.e-5
    impulse = np.diff(p[31:58].reshape(3, 9), prepend=np.zeros((3, 1)), axis=1)
    angular = 30*TICK*8*np.hypot(abs(impulse).sum(), (END > .21)/.79)
    return np.array(values), angular, max(gaps)
