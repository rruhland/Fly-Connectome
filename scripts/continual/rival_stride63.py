"""CL2063. Fresh complete matches and matched controls under the unchanged native referee."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import rival_fresh as old, rival_fresh_expand as expansion
from . import rival_stride63_live as live, rival_restore55_return as retreat
from . import rival_stride63_reissue as archive
from .rival_stride63_reissue import ROOT,PLAN,sample
from .rival_fresh import job,proof,pressure,reference,opening,witness

RESERVE=ROOT.parent/"tt2437_cl2063_roster"
DECK=RESERVE/"allocation.json"
LOCK=ROOT/"lock.json"
SEED=32206300
ROLES=("carry","frozen","reference")


class Withdraw(reference.player.Controller):
    def point(self):
        super().point()
        self.withdraw=None

    def cue(self,t,ref,f):
        super().cue(t,ref,f)
        self.withdraw=retreat.begin(self.branch,self.move.trigger,self.limits,self.home)

    def command(self,t,u):
        stock=super().command(t,u)
        return stock if self.withdraw is None else self.withdraw.step(u,self.ref,stock)


Controller=opening.extend(live.extend(Withdraw))


def learner(ordinary,model):
    previous,direction=model
    return Controller(ordinary,*previous,opening=direction)


@contextmanager
def protocol():
    from scripts.experimental import tt562_rehearsal_course as allocator
    pool,_=allocator.S.match.measured()
    _,(_,_,bank,locked)=reference.library("earlier")
    extra=set()
    prior,_=sample.trained(extra)
    def library(files):
        modules=(live,live.glide,live.glide.support,live.glide.center,live.glide.prior,live.pressure,
                 sample,old,job,proof,pressure,reference,witness,archive,retreat,expansion,
                 allocator,pool,pool.reference)
        files.update({*map(Path,locked),PLAN,Path(__file__),*extra,ROOT/"public.json",
                      *(Path(m.__file__) for m in modules)})
        return bank,opening.load(files)

    original_player=job.player
    original_state=job.state
    def player(role,practice):
        a=original_player(role,practice)
        if role!="reference":
            a.flight=live.Track(prior,role=="carry")
        return a
    def state(a):
        result=original_state(a)
        if hasattr(a,"flight"):
            result=dict(result,transit=a.flight.signature())
        return result

    def controller(role):
        return old.learner if role=="reference" else learner
    with (patch.multiple(job,ROOT=ROOT,RESERVE=RESERVE,DECK=DECK,PLAN=PLAN,LOCK=LOCK,
                         SEED=SEED,ROLES=ROLES,library=library,controller=controller,
                         player=player,state=state),
          patch.multiple(proof,ROOT=ROOT,DECK=DECK,ROLES=ROLES)):
        yield


def check(deck):
    allocation=json.loads(DECK.read_bytes())
    assert allocation["deck"]==deck and allocation["seed"]==SEED and allocation["study"]==str(PLAN)
    stamps=deck["fingerprints"]
    assert len(stamps)==len(set(stamps.values()))==40
    assert not any(91000000<=int(k)<=91099999 for k in stamps)
    for k in range(2433,2437):
        path,=ROOT.parent.glob(f"tt{k}_cl*_roster/allocation.json")
        prior=json.loads(path.read_bytes())["deck"]["fingerprints"]
        assert set(stamps).isdisjoint(prior)
        assert set(stamps.values()).isdisjoint(prior.values())


def allocate():
    from scripts.experimental import tt562_rehearsal_course as allocator
    pool,raw=allocator.S.match.measured()
    eligible=pool.eligible
    enrollment=[]
    def enroll(records,deny,bounds):
        a=eligible(records,deny,bounds)
        b=eligible(records,deny,expansion.broader(bounds))
        assert len(a)<=19 and set(a).issubset(b)
        enrollment.append((len(a),len(b),bounds.copy()))
        return b
    with protocol(),patch.object(pool,"eligible",enroll):
        job.allocate()
        deck=job.roster()[0]
        check(deck)
    (prior,n,bounds),=enrollment
    rows=expansion.describe(deck,raw,pool,bounds)
    report=dict(old=prior,current=n,limits=bounds.tolist(),extended=expansion.broader(bounds).tolist(),
                measured=rows,pins=job.pins([LOCK,DECK,PLAN,Path(__file__),Path(expansion.__file__)]))
    with (ROOT/"ranges.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(prior,n,sum(bool(r["outside"]) for r in rows if r["assessment"]))


@contextmanager
def court(role):
    if role not in ROLES:
        raise ValueError(role)
    with protocol():
        inputs=job.roster()
        check(inputs[0])
        with patch.object(job,"roster",lambda:inputs):
            yield inputs


def play(role):
    with court(role),pressure.clearance.fast.enabled():
        job.run(role)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="allocate":
        allocate()
    elif sys.argv[1]=="witness":
        from . import rival_stride63
        witness.verify(sys.argv[2],rival_stride63)
    else:
        play(sys.argv[1])
