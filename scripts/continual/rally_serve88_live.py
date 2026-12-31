"""CL2088. Read only the acquired coefficients and issue a single public opening."""
from pathlib import Path
import json
import numpy as np

from . import rally_serve88_prior as movement

MODEL = Path("artifacts/cl2088_rally_serve/movement.json")


def load(files):
    files.update((MODEL, Path(__file__), Path(movement.__file__),Path(movement.drive.__file__)))
    model = json.loads(MODEL.read_bytes())
    data = movement.Skill(**{k:np.array(model[k]) for k in ("speed","lag","correction","mode","projection")})
    if data.projection.shape != (2,2) or not np.isfinite(data.projection).all() or any(v.shape != (n,) or not np.isfinite(v).all()
           for v,n in zip(vars(data).values(), (5,5,11,11), strict=False)):
        raise ValueError("invalid opening")
    return data


def extend(base):
    """Wrap an existing controller, keeping its fallback and incoming memory."""
    class Controller(base):
        def __init__(self, ordinary, *args, serve, **kwargs):
            super().__init__(ordinary, *args, **kwargs)
            self.serve = serve

        def point(self):
            super().point()
            self.rising = movement.Opening(self.ordinary.player.acquired, self.limits, self.serve)

        def step(self, receipt, x, q, ref, view):
            n = len(self.ordinary.requests)
            default = super().step(receipt, x, q, ref, view)
            f = self.ordinary.player.f if n < len(self.ordinary.requests) else None
            u = self.rising.issue(x, q, ref, f, self.ordinary.recovering)
            if u is None:
                return default
            self.previous = u.copy()
            return u
    return Controller
