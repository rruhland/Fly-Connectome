"""Summarize physical practice separately from frozen, complete-point assessments."""
from statistics import median
from . import tt474_carried_rally_course as course
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json


def rates(nums):
    return dict(total=sum(nums),median=median(nums),zero=nums.count(0),maximum=max(nums),scores=nums)


def report():
    plan=course.seal()
    stages={}
    for wave in range(course.WAVES):
        file=course.checkpoint(wave)
        if not file.exists():continue
        data=_read(file)
        if data["plan"]!=_hash(course.PLAN):raise ValueError("Changed physical lesson")
        r=data["rows"]
        if [a["id"] for a in r]!=[c["id"] for c in plan["course"][:len(r)]]:
            raise ValueError("Practice games out of order")
        for game in r:
            if game["won"]:
                success=game["forks"][-1]
                if not success["paid"] or success["actual"]["own"]<=game["before"]["own"]:
                    raise ValueError("Unpaid practice correction")
                if success["actual"]["actions"]!=digest_json(game["commands"]) or success["actual"]["events"]!=digest_json(game["events"]):
                    raise ValueError("Changed native practice evidence")
        info=dict(completed_lessons=len(r),main_points=len(r),alternate_points=sum(len(a["forks"]) for a in r),
                  corrected=sum(a["won"] for a in r),shared_contexts=len(data["book"]))
        for cohort in ("course","transfer"):
            path=course.ROOT/f"{cohort}-{wave}.json.gz"
            if path.exists():
                checks=_read(path)
                if checks["checkpoint"]!=_hash(file):raise ValueError("Different frozen policy on assessment")
                v=checks["rows"]
                if len(v)==len(plan[cohort]):
                    info[cohort]=dict(before=rates([a["original"] for a in v]),after=rates([a["own"] for a in v]))
        stages[wave]=info
    _write(course.ROOT/"results.json",stages)
    return stages


if __name__=="__main__":
    print(report())
