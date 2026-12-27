"""CL1882. Matched releases on new joint responses. Conditions stay evaluator-side."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import entry_repeat as previous, depth_practice_score as control
from .entry_repeat import trial, sessions, films, motor, fresh, pair, old

ROOT = Path("artifacts/cl1882_depth_rescue")
JS = Path(__file__).with_suffix(".cjs")
FIRST = 188201
ROLES = ("online","fixed","base","mirror")


def body(i):
    g,k = divmod(i,4)
    return 2*g+int(k==2)


def profile(i):
    rng = np.random.default_rng(1882100+body(i))
    draw = np.random.default_rng(1882200+i)
    grip = (-1)**(i//4+int(i%4==2))*rng.uniform(1.1,3.55)+draw.uniform(-.35,.35)
    mount = (*rng.uniform(-.008,.008,2),rng.uniform(-2.6,2.6))
    return (grip,int(draw.integers(208,265)),mount,rng.uniform(.002,.024),
            rng.uniform(.750,.819) if i<24 else None)


def curves(i):
    u = np.random.default_rng(1882300+body(i)).uniform
    t = np.arange(1.,10.)
    x = np.array(fresh.response(i+240)[0])
    late = np.column_stack([np.zeros(3),x[:,:-1]])
    x += u(.08,.56,(3,1))*(late-x)
    x += u(.055,.235,(3,1))*np.exp(-u(.16,.42,(3,1))*t)*np.sin(t*u(1.2,2.1,(3,1)))
    x[:,-1] = 1.
    return [x.tolist()]*2


def inputs():
    return [*previous.inputs(),Path(previous.__file__),Path(__file__),ROOT/"PROTOCOL.md",JS,
            control.FIT,control.RESULT,Path(control.__file__),Path(control.skill.__file__)]


def path(i,k):
    return ROOT/k/f"{fresh.mode(i)}-{i}.json.gz"


def use(i,k):
    if k in ("online","fixed") or i>=24:
        return True
    row, = pair.read(path(i,"online"))
    return any(t.get("depthChange",{}).get("sign") for t in row["trace"])


def law(k):
    return dict(motor.weights(),depth=pair.read(control.FIT)["w"],
                polarity={"base":0,"mirror":-1}.get(k,1),freeze=k=="fixed")


@contextmanager
def config(i,k):
    dest = ROOT/k
    with (patch.multiple(sessions.study,FIRST=FIRST,curves=curves,profile=profile,
                         launch=fresh.launch,group=lambda j:(j//4)%4,slot=lambda j:j),
          sessions.base.config(i,fresh.mode(i),dest),
          patch.multiple(trial,JS=JS,policy=lambda:np.array(law(k),dtype=object))):
        yield


def generate(stream):
    sources = inputs()
    for i in range(stream,28,2):
        for k in ROLES:
            if not use(i,k):
                continue
            dest = ROOT/k
            if (dest/f"cost-{fresh.mode(i)}-{i}.json").exists():
                continue
            dest.mkdir(exist_ok=True)
            pins = films.src.pins(sources+([path(i,"online")] if k in ("base","mirror") else []))
            with config(i,k):
                trial.generate(i,fresh.mode(i),pins)


if __name__=="__main__":
    generate(int(sys.argv[1]))
