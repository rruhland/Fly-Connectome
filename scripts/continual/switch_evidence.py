"""CL1925. Independent responsive trials with the CL1924 learned movement."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import joint_surplus_fit as learn, recognize_motion as test
from . import recognize_motion_score as audit, drop_start, contrast_filter_score as history

ROOT = Path("artifacts/cl1925_switch_evidence")
JS = Path(__file__).with_suffix(".cjs")
RESULT = ROOT/"results.json.gz"
FIRST = 192501
INPUTS, CONFIG = test.inputs, test.config
TOOLS = (
    ((19.59,4.826,.25),(35.,5.,.08)),
    ((11.5,2.6,.34),(23.,5.2,.12)),
    ((27.,4.6,.37),(43.,8.,.07)),
    ((15.,3.3,.24),(31.,4.,.22)),
)


def profile(i):
    g = i//6
    u = np.random.default_rng(1925010+g).uniform
    h = np.random.default_rng(1925100+i).integers(200,253)
    return ((-1)**g*u(.9,3.6),int(h),(u(-.008,.008),u(-.008,.008),u(-2.55,2.55)),
            u(.002,.024),.62 if i<24 else None)


def curves(i):
    return test.study.old.curves(4*(i//6)+1592)


def inputs():
    return [*INPUTS(),Path(__file__),ROOT/"PROTOCOL.md",JS,learn.MODEL,history.RESULT,
            *(Path(m.__file__) for m in (test,audit,drop_start,learn,learn.actor,learn.actor.source,
                                         history,history.model,history.score))]


def weights():
    assert sha256(learn.MODEL.read_bytes()).hexdigest()=="e378f91b9e4f26b2e75898ca9376c84d67611c4a11564b7a4d20d85d0d3709ed"
    return test.pair.read(learn.MODEL)["models"]["independent"]["w"]


@contextmanager
def config(i,k,law):
    modes = TOOLS[(i//6)%4]
    with patch.object(drop_start,"TOOLS",dict.fromkeys(drop_start.TOOLS,modes)), CONFIG(i,k,law) as hits:
        yield hits


@contextmanager
def active():
    with (patch.multiple(test,ROOT=ROOT,JS=JS,FIRST=FIRST,profile=profile,curves=curves,inputs=inputs,
                         weights=weights,config=config,distill=SimpleNamespace(apply=learn.actor.rates,
                                                               __file__=learn.actor.__file__)),
          patch.object(audit,"RESULT",RESULT)):
        yield


if __name__=="__main__":
    with active():
        if sys.argv[1]=="verify":
            audit.main()
        else:
            test.generate(int(sys.argv[1]))
