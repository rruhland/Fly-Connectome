"""Direct reference recall after the first return with continual demonstration credit."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt621_later_recall as confirmation, tt613_report as audit
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

L = confirmation.L
T = L.T
A = T.A
ROOT = Path("artifacts/tt622_continual_recall")
PLAN = ROOT/"protocol.json"
SOURCE = Path("artifacts/tt595_every_receive")
ORIGINAL = T.point
ROLES = T.ROLES


def stock(stage,i,role):
    return SOURCE/f"live-{168+i:03}-stock.json.gz"


@lru_cache(maxsize=1)
def library():
    with np.load(L.BANK) as data:
        return L.Library(data)


class Memory:
    """A reward trace travels with its demonstration across different retrievals."""
    def __init__(self,role,state=None):
        self.role = role
        state = state or dict(n=0,wins=0,belief={})
        self.n,self.wins = state["n"],state["wins"]
        self.belief = dict(state["belief"])

    def state(self):
        return dict(n=self.n,wins=self.wins,belief=dict(self.belief))

    def update(self,eligibility,legal):
        if self.role=="frozen" or eligibility is None:
            return
        assert len(set(eligibility))==3
        delta = float(legal)-(4+self.wins)/(5+self.n)
        for k in eligibility:
            self.belief[k] = float(np.clip(self.belief.get(k,0.)+delta,-1.1,1.1))
        self.n += 1
        self.wins += int(legal)

    def read(self,examples,ids):
        logits = [self.belief.get(k,0.) for k in ids]
        if max(logits)==min(logits):
            return examples.mean(0),[1/3]*3
        w = np.exp(logits)
        w /= w.sum()
        return (examples*w[:,None,None]).sum(0),w.tolist()


class Player(T.Player):
    def __init__(self,memory,paid,bank):
        T.game.Policy.__init__(self,None)
        self.clock = A.phase_player()
        self.memory = memory
        self.waiting = False
        self.active = None
        self.updates = []
        self.bank = bank
        self.paid = paid

    def award(self,legal):
        a = self.active
        ids = a.get("ids") if a else None
        self.updates.append(dict(t=self.tick-1,legal=legal,eligibility=ids,onset=a["t"] if a else None))
        self.memory.update(ids,legal)
        self.active = None
        self.waiting = False
        self.paid += int(legal)

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        if self.active is None and self.paid and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(t=self.tick,memory=digest_json(self.memory.state()))
            self.windows.append(self.active)
        a = self.active
        v = u
        if a is not None:
            j = self.tick-a["t"]
            if j==10 and x is not None and x[4]<-.85:
                entries,examples = self.bank.read(x,q,ref)
                ids = [str(int(self.bank.leg[i])) for i in entries]
                target,weights = self.memory.read(examples,ids)
                a.update(entries=entries,ids=ids,weights=weights,target=target.tolist(),
                         x=x.tolist(),q=q.tolist(),ref=ref.tolist())
            if 10<=j<15 and "target" in a:
                v = u.copy()
                v[:5] = np.clip((np.clip(a["target"][j-10],lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
        self.changed += int(max(abs(v-u))>=.025)
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def point(card,shot,j,count,unused,memory):
    with patch.object(T,"Player",lambda model,bank:Player(bank,count,library())):
        return ORIGINAL(card,shot,j,count,None,memory)


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Memory,point=point,old=SimpleNamespace(path=stock))


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    confirmation.check()
    history = confirmation.ROOT/"summary.json"
    assert _read(history)["passed"]
    source = SOURCE/"protocol.json"
    deck = _read(source)["decks"]["closing"]
    files = [Path(__file__),Path(T.__file__),Path(L.__file__),Path(audit.__file__),L.BANK,L.PLAN,
             confirmation.PLAN,history,source,Path(A.__file__)]
    for i in range(24):
        f = stock("fresh",i,"stock")
        z = _read(f)
        assert z["complete"] and A.S.match.verify_stream(z,deck,i)==z["returns"]
        files.append(f)
    p = dict(deck=deck,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
             roles=ROLES,assignment="The 24 TT595 closing starts in order with TT553 through the first legal "
             "return. After it, retrieve three distinct past motor demonstrations at the public cue plus ten "
             "controls if still inbound. Use their weighted next five reference goals under current joint limits. "
             "Credit all three with the public score minus the previous smoothed rate. A change affects relative "
             "confidence when some of the movements appear with other neighbors. Compare carry, reset per new "
             "streak, fixed weights, and archived TT553. Complete every assigned stream. Historical diagnostic.",
             gate="Require an arm to exceed TT553 both in full total and median among starts that reached one. "
                  "To pursue this learning rule require carry also to exceed fixed and reset on total and on "
                  "median after reaching one. Report all starts, including zeros, and changed decision counts.")
    _write(PLAN,p)
    print(len(p["deck"]["assessment"]))


def run(role):
    with context():
        T.run(role)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=("design",*ROLES))
    role = ap.parse_args().mode
    design() if role=="design" else run(role)
