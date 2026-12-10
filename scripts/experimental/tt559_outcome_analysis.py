"""Disclose all measured depth bins, help source contributions and prior learned losses."""
from collections import Counter
from . import tt559_learner_body as R, tt559_direct_transfer as F
from .tt4_transfer_trial import _hash, _read, _write

REPORT=R.ROOT/"depth-and-origin.json"


def report():
    p=R.seal();data=_read(R.RESULT);w=_read(F.RESULT) if F.RESULT.exists() else None
    original={r['id']:r for r in p["cases"]}
    ordinary=[r for r in data["rows"]if not r["known_regression"]]
    def summarize(rows):
        result=dict(n=len(rows),previous_paid=sum(r["original"]["legal"]for r in rows),
            preferred=dict(Counter(r["preferred"]or"zero"for r in rows)),roles={})
        for alt in ("fallback","half","mentor"):
            a=[r["roles"][alt]for r in rows if alt in r["roles"]]
            result["roles"][alt]=dict(physical_runs=len(a),matched_paid_coverage=sum(q["native_match"]for q in a),
                material_issued=sum(q["changed"]>0 for q in a),
                gains=sum(q["advantage"] is not None and q["advantage"]>0 for q in a),
                lost=sum(q["advantage"] is not None and q["advantage"]<0 for q in a),
                newly_paid_powered=sum(q["advantage"]==1 and q["paid"]["powered"]for q in a),
                cpu_seconds=sum(q["cpu_s"]for q in a))
        if w:
            ids={r["id"]for r in rows}
            A=[r for r in w["rows"]if r["id"]in ids]
            result["exclusion_test"]=dict(resolved=sum(q["matched"]for q in A),
                 qualified_gains=sum(q["advantage"] is not None and q["advantage"]>0 for q in A),
                 lost=sum(q["advantage"] is not None and q["advantage"]<0 for q in A),
                 true_new=sum(q["advantage"]==1 and q["graded"]["powered"]for q in A),
                 material=sum(bool(q["changed_clocks"])for q in A))
        return result
    exact_signed=None
    if w:
        sig=[]
        for a in p["cases"]:
            if a.get("known_exact_regression_diagnostic"):continue
            held=_read(F.result_path(a));original_trajectory=R.first_arrival(a)
            same=("actions" in held and held["actions"]==original_trajectory["actions"][:len(held["actions"])])
            sig.append(dict(id=a["id"],equal_signed_prefix_through_actual_evaluation=bool(same),
                            original_source=a["source"],alternate_source=str(F.result_path(a))))
        exact_signed=dict(equal=sum(r["equal_signed_prefix_through_actual_evaluation"] for r in sig),attempted=len(sig),rows=sig)
    out=dict(protocol_sha256=_hash(R.PLAN),practice_sha256=_hash(R.RESULT),
        own_held_sha256=_hash(F.RESULT)if w else None,actual_direct_activity=exact_signed,
        primary_depth_is_unchanged=-.55,secondary_descriptive_depth=-.685,
        all=summarize(ordinary),width={v:summarize([a for a in ordinary if a["width"]==v])for v in ("compact","lateral")},
        depth={name:summarize([r for r in ordinary if f(original[r["id"]]["actual_landed_depth"])])
          for name,f in (("at_or_deeper_685",lambda y:y<=-.685),("shallower_685",lambda y:y>-.685))},
        deeper_by_width={v:summarize([r for r in ordinary
                                    if r["width"]==v and original[r["id"]]["actual_landed_depth"]<=-.685])
                          for v in ("compact","lateral")},
        known_exact_restoration=[r for r in data["rows"]if r["known_regression"]])
    _write(REPORT,out)


if __name__=="__main__":report()
