"""CL1938. Independently responsive trials on a fixed ball in a shifting setup."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import first_material as source, switch_evidence as stress
from .first_material import exp, pair, sessions, films, audit

ROOT = Path("artifacts/cl1938_steady_sessions")
RESULT = ROOT/"results.json.gz"
FIRST = 193801
MATERIALS = ("soft","ordinary")
NAMES = ("rehearsal","broad")


def intervention(i):
    g,j = divmod(i,6)
    return (g in (0,2) and 3<=j<=4,g in (1,2) and 3<=j<=4)


def profile(i,law):
    g = i//6
    changed,_ = intervention(i)
    u = np.random.default_rng(1938100+g).uniform
    a = (-1)**g*u(.9,3.6)
    h = np.random.default_rng(1938500+i).integers(200,253)
    if changed:
        u = np.random.default_rng(1938200+g).uniform
    pos = (u(-.008,.008),u(-.008,.008),u(-2.55,2.55))
    age = u(.018,.024) if changed else u(.003,.012)
    level = .54 if law=="soft" else .62
    return a,int(h),pos,age,level if i<24 else None


def curves(i):
    return exp.study.old.curves(4*(i//6)+2056+int(intervention(i)[1])*72)


def tool(i):
    return stress.TOOLS[(i//6+1+int(intervention(i)[1]))%4]


def inputs():
    return [*source.inputs(),ROOT/"PROTOCOL.md",Path(__file__),Path(stress.__file__),
            Path(stress.drop_start.__file__),Path(exp.sessions.study.__file__),
            Path(exp.study.old.__file__),Path(exp.trial.__file__),Path(exp.fresh.__file__)]


def path(i,k,law):
    return ROOT/k/law/f"{exp.fresh.mode(i)}-{i}.json.gz"


@contextmanager
def config(i,k,law):
    assert k in NAMES and law in MATERIALS
    js = source.JS if k=="broad" else exp.JS
    cell = exp.policy("rehearsal")
    if k=="broad":
        cell = dict(cell,earlier=source.weights())
    with (patch.multiple(exp.sessions.study,FIRST=FIRST,curves=curves,profile=lambda j:profile(j,law),
                         launch=exp.fresh.launch,group=lambda j:(j//6)%4,slot=lambda j:j),
          patch.object(stress.drop_start,"TOOLS",dict.fromkeys(stress.drop_start.TOOLS,tool(i))),
          sessions.base.config(i,exp.fresh.mode(i),ROOT/k/law),
          patch.multiple(exp.trial,JS=js,policy=lambda:np.array(cell,dtype=object))):
        yield


def generate(k):
    pins = films.src.pins(inputs())
    for i in range(26):
        for law in MATERIALS if i<24 else MATERIALS[:1]:
            p = path(i,k,law)
            if p.with_name("cost-"+p.name.removesuffix(".gz")).exists():
                continue
            p.parent.mkdir(parents=True,exist_ok=True)
            with config(i,k,law):
                exp.trial.generate(i,exp.fresh.mode(i),pins)


if __name__=="__main__":
    generate(sys.argv[1])
