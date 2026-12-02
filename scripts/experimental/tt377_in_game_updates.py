"""Freeze writes at two real point entrances on the continuous ordinary course."""
import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt371_long_ordinary as course
from . import tt361_exact_transfer as exact
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt377_in_game_updates")
PLAN = ROOT / "protocol.json"


def seal():
    if PLAN.exists():
        p = _read(PLAN)
        pins = p["pins"].copy()
        correction = ROOT / "reporting-correction.json"
        if correction.exists():
            fix = _read(correction)
            if fix["original_plan"] != _hash(PLAN) or pins[str(Path(__file__))] != fix["original_runner"]:
                raise ValueError("Report correction is for a different original experiment")
            pins[str(Path(__file__))] = fix["corrected_runner"]
        if any(_hash(Path(f)) != v for f,v in pins.items()):
            raise ValueError("Changed experiment input")
        return p
    current = _read(course.LIVE)
    n = len(current["rows"])
    if n < 8:
        raise ValueError("The original first eight training records are unavailable")
    p = course.seal()["decks"]["practice"]
    files = (Path(__file__), course.PLAN, course.SIX, course.G.weights(course.SIX))
    selected = [p["practice"][i] for i in (0,12)]
    plan = dict(pins={str(f):_hash(f) for f in files}, rows_already_seen=8, rows_written_at_manifest=n,
                seen_live_rows=[digest_json(r) for r in current["rows"][:8]], cards=selected,
                shots={str(c["id"]):p["shots"][str(c["id"])] for c in selected},
                design="Retrospective first point and first post-midpoint point. Both cards and the exact midpoint comparison were chosen in the orchestrator and implementer discussion when eight points had finished. The disk manifest was written after the midpoint game completed. Treat the second case as fixed by chronology with this late registration; no claim of a prospectively sealed sample. Re-run both whole games with the normal physical arm and opponent, loading the exact motor bank from the original point entrance and freezing all within-point writes. All launches, draws, initial parameters and physics stay matched. Equal physical arrivals are tested individually only through the first different incoming. Report entire play, every fault, bank growth and first changed command.")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN, plan)
    return plan


def run(k):
    p = seal()
    index = (0,12)[k]
    c = p["cards"][k]
    if k:
        course.validate_training(course.MID, 12)
    src = course.MID if k else course.SIX
    live = _read(course.LIVE)
    if [digest_json(r) for r in live["rows"][:p["rows_already_seen"]]] != p["seen_live_rows"]:
        raise ValueError("Original enrolled training records changed")
    if len(live["rows"]) <= index:
        raise RuntimeError("Enrolled live point is pending")
    origin = live["rows"][index]
    if c != live["cards"][index] or origin["memory"]["before"] != _read(src)["rows"][-1]["memory"]["after"]:
        raise ValueError("Incoming memories differ")
    setup = dict(assessment=[c], shots={str(c["id"]):p["shots"][str(c["id"])]}, cap=course.G.CAP,
                 protocol_sha256=_hash(PLAN))
    plan, dest = ROOT/f'{c["id"]}-plan.json', ROOT/f'{c["id"]}-frozen.json.gz'
    if plan.exists() and _read(plan)!=setup:
        raise ValueError("Launch changed")
    _write(plan,setup)
    def shots(f):
        if Path(f)!=course.G.FEEDS:
            raise ValueError("Changed physical launch collection")
        return {c["id"]:setup["shots"][str(c["id"])]}
    with (patch.object(course.G, "checked", lambda:setup), patch.object(course.G, "FORKS", ()),
          patch.object(course.G, "CAP", setup["cap"]), patch.object(course.G.MP, "measured_launches", shots),
          patch.object(course.G.active, "Trace", course.h.HighTrace), course.h.old.base.native.driver.enabled()):
        course.G.evaluate(role="tt377-frozen", plan=plan, path=dest, source=src, draw_count=1, live=False)
    frozen = course.h.finished(dest,1)["rows"][0]
    if not (origin["shot"]==frozen["shot"] and origin["opponent_seed"]==frozen["opponent_seed"] and
            origin["memory"]["before"]==frozen["memory"]["before"]==frozen["memory"]["after"]):
        raise ValueError("Different starting context")
    fa, la = frozen["actions"], origin["actions"]
    first = next((i for i,(a,b) in enumerate(zip(fa,la)) if a!=b), None)
    t = min(len(fa),len(la)) if first is None else first
    def before(row):
        return [e for e in row["events"] if e["time"] <= t*course.h.DT+1e-9]
    if before(frozen)!=before(origin):
        raise ValueError("Physical prefix diverged before commands")
    shared = []
    for leg in range(min(len(frozen["placements"]["delivered"]),len(origin["placements"]["delivered"]))):
        a,b = exact.info(frozen,leg),exact.info(origin,leg)
        if a["arrival"] is None or a["arrival"]!=b["arrival"]:
            break
        shared.append(dict(leg=leg, arrival=a["arrival"], frozen=a, updating=b))
    previous = course.h.old.base.native.audit(before(origin), opening_side=1)["learner"]
    if first is not None and previous == 0:
        raise ValueError("Diverged before the first legitimate experienced write")
    def summary(row):
        return dict(score=[row["score"][s] for s in ("learner","opponent")],end=row["events"][-1],
                    new_fragments=row["planner"].get("credited_fragments",0),memory=row["memory"])
    result=dict(id=c["id"],assignment=index+1, course_step=index+7, source=_hash(src),
                immutable_live_row=digest_json(origin), frozen_tape=_hash(dest), equal_event_prefix=True,
                first_changed_control=first, earned_before_change=previous, shared=shared,
                updating=summary(origin),frozen=summary(frozen))
    _write(ROOT/f'{c["id"]}-comparison.json',result)
    print(c["id"],first,previous,result["frozen"]["score"],result["updating"]["score"],len(shared),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","first","midpoint"))
    stage=parser.parse_args().stage
    if stage=="seal":seal()
    else:run(int(stage=="midpoint"))
