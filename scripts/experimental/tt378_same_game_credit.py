"""Let only the current rally supply the new memory on its own original terminal ball."""
from collections import deque
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt371_long_ordinary as course
from . import tt361_exact_transfer as exact
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt378_same_game_credit")
PLAN = ROOT / "protocol.json"
BASE = course.ROOT / "fresh-six.json.gz"


def seal():
    doc = course.h.finished(BASE,8)
    cases = []
    for c,r in zip(doc["cards"],doc["rows"],strict=True):
        offers = r["placements"]["delivered"]
        terminal = offers[-1] if offers and not offers[-1]["near_landed"] else None
        leg = terminal["leg"] if terminal else None
        if leg is not None and leg != r["score"]["learner"]:
            raise ValueError("Point did not end on that graded receive")
        cases.append(dict(card=c,shot=r["shot"],leg=leg,baseline_score=[r["score"][x] for x in ("learner","opponent")],
                          end=r["tt287"],actual_incoming=None if leg is None else exact.info(r,leg)["arrival"]))
    paths=[Path(__file__),BASE,course.SIX,course.G.weights(course.SIX),course.PLAN]
    p=dict(inputs={str(f):_hash(f) for f in paths}, cases=cases,
           design="All enrolled TT371 fresh-six frozen games. No missing shot is replaced. Zero previous true arm returns yields no possible within-game credit. Otherwise let stock play from launch and learn as usual from each official own award, but read only its original bank until the end of its last previous actual legal stroke. Only the next receive can use what the arm learned within this same rally. Activation time is a retrospective diagnostic. Native state, release, target label and hidden features never enter the motor planner. Require an exact signed prefix, native event history, identical incoming and genuine powered answer. No new practice across games.")
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Scope changed")
    _write(PLAN,p)
    return p


def try_ball(case, original):
    card = case["card"]
    ident = card["id"]
    leg = case["leg"]
    dest, plan = ROOT/f"{ident}.json.gz", ROOT/f"{ident}-plan.json"
    setup = dict(practice=[card],shots={str(ident):case["shot"]},cap=2*leg+3,
                 min_practice_starts=1,dose=10**8,protocol_sha256=_hash(PLAN))
    _write(plan,setup)
    play = course.G.MP.play
    def act(*args,**kwargs):
        arena, player = args[0], args[10]
        original_bank = copy(player.priors)
        original_bank.online = deque(player.priors.online,maxlen=player.priors.online.maxlen)
        if hasattr(original_bank,"stamp"):
            original_bank.stamp=None
        initial = original_bank.digest()
        if initial != original["memory"]["before"]:
            raise ValueError("Wrong initial memory")
        step, exchange = player.step, arena.exchange
        boundary = None
        digest_on_read = None
        tick = 0
        def motor(*obs,**kw):
            nonlocal digest_on_read
            if boundary is None:
                with patch.object(player,"priors",original_bank):
                    return step(*obs,**kw)
            if digest_on_read is None:
                digest_on_read = player.priors.digest()
            return step(*obs,**kw)
        def world(*commands,**kw):
            nonlocal boundary,tick
            ans=exchange(*commands,**kw)
            tick+=1
            if boundary is None and any(e["kind"]=="legal_return" and e["side"]==1 for e in ans[-1]["events"]):
                actual = course.h.old.base.native.audit(arena.events,opening_side=1)["learner"]
                if actual == leg:
                    boundary=tick
            return ans
        with patch.object(arena,"exchange",world), patch.object(player,"step",motor):
            result=play(*args,**kwargs)
        if original_bank.digest()!=initial or boundary is None or digest_on_read is None:
            raise ValueError("Read isolation or handover failed")
        result["current_rally"]=dict(boundary=boundary, before=initial, earned=digest_on_read)
        return result
    def shots(f):
        if Path(f)!=course.G.FEEDS:
            raise ValueError("Different recorded release file")
        return {ident:case["shot"]}
    with (patch.object(course.G,"checked",lambda:setup),patch.object(course.G,"FORKS",()),
          patch.object(course.G,"CAP",setup["cap"]),patch.object(course.G.MP,"measured_launches",shots),
          patch.object(course.G.MP,"play",act),patch.object(course.G.active,"Trace",course.h.HighTrace),
          course.h.old.base.native.driver.enabled()):
        course.G.evaluate(role="current-rally", plan=plan,path=dest,source=course.SIX,draw_count=1,live=True)
    row = _read(dest)["rows"][0]
    info = row["current_rally"]
    h = info["boundary"]
    cutoff = lambda r:[e for e in r["events"] if e["time"]<=h*course.h.DT+1e-9]
    near=exact.info(row,leg)
    if (np.asarray(row["actions"][:h]).tobytes()!=np.asarray(original["actions"][:h]).tobytes() or
        cutoff(row)!=cutoff(original) or near["arrival"]!=case["actual_incoming"] or
        course.h.old.base.native.audit(cutoff(row),opening_side=1)["learner"]!=leg):
        raise ValueError("Invalid physical comparison")
    diff = next((i for i,(a,b) in enumerate(zip(row["actions"],original["actions"])) if a!=b),None)
    return dict(id=ident,leg=leg,hand_over=info,first_changed_control=diff,target=near,
                score=[row["score"][s] for s in ("learner","opponent")],source_sha256=_hash(dest))


def run():
    p=seal()
    originals={r["shot"]["id"]:r for r in _read(BASE)["rows"]}
    rows=[]
    for c in p["cases"]:
        i=c["card"]["id"]
        if c["leg"] is None or c["leg"]==0:
            result=dict(id=i,leg=c["leg"],baseline_score=c["baseline_score"],
                        reason="no ending delivery" if c["leg"] is None else "no earlier reward to learn from",end=c["end"])
        else:
            result=try_ball(c,originals[i])
        rows.append(result)
        _write(ROOT/"results.json",dict(plan=_hash(PLAN), rows=rows,complete=len(rows)==8))
        print(i,c["leg"],result.get("first_changed_control"),result.get("target",{}).get("answered"),flush=True)


if __name__=="__main__":
    run()
