"""Report every complete game, physical motor interventions, and receipt-matched outcomes."""
from collections import Counter
from statistics import median

from . import tt450_live_control as exp
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write


def same_deliveries(left, right):
    def arrivals(row):
        return {exp.t.C.mixed.h.arrival(row["events"], shot): (
                    bool(shot["near_landed"]), bool(shot["near_landed"] and j+1 < len(delivered)))
                for delivered in [row["placements"]["delivered"]] for j, shot in enumerate(delivered)}
    a,b = arrivals(left),arrivals(right)
    return [[a[k],b[k]] for k in a.keys() & b.keys()]


def describe(rows):
    scores = [r["score"]["learner"] for r in rows]
    shots = [z for r in rows for z in r["chosen"] if z["credited"]]
    delivered = [r["placements"]["delivered"] for r in rows]
    return dict(returns=sum(scores), powered=sum(bool(o["near_landed"]) for d in delivered for o in d[:-1]),
                median=median(scores), zeros=scores.count(0), five=sum(x>=5 for x in scores),
                ten=sum(x>=10 for x in scores), highest=max(scores), all=scores,
                absent=sum(not d for d in delivered), offers=sum(map(len,delivered)),
                command_choices=dict(Counter(z["decision"].get("chosen_kind","frozen") for z in shots)),
                probe_after_first=sum(z["public_index"]>1 and z["decision"].get("chosen_kind")=="explore" for z in shots),
                motor_change_after_first=sum(z["public_index"]>1 and z["peak_actual_change"]>.01 for z in shots))


def compare(a,b):
    rows = []
    for left,right in zip(a,b,strict=True):
        assert left["id"] == right["id"]
        pairs = same_deliveries(left,right)
        rows.append(dict(id=left["id"],same_commands=digest_json(left["actions"])==digest_json(right["actions"]),
                         scores=[v["score"]["learner"] for v in (left,right)],
                         same_receipts=len(pairs), powered_gain=sum(y[1] and not x[1] for x,y in pairs),
                         powered_loss=sum(x[1] and not y[1] for x,y in pairs)))
    return rows


def summarize():
    all_roles = {}
    results = {}
    for stage,names in exp.ROLES.items():
        all_roles[stage] = {}
        results[stage] = {}
        for role in names:
            data = _read(exp.ROOT/f"{stage}-{role}.json.gz")["rows"]
            if len(data) != exp.PANELS[stage]:
                raise ValueError("The assigned panel is incomplete")
            results[stage][role] = describe(data)
            all_roles[stage][role] = data
    pairs = {f"held-{other}-to-live": compare(all_roles["held"][other],all_roles["held"]["live"])
             for other in ("between","previous")}
    pairs["practice-between-to-live"] = compare(all_roles["practice"]["between"],all_roles["practice"]["live"])
    _write(exp.ROOT/"results.json",dict(totals=results,paired=pairs))
    print(results,flush=True)


if __name__ == "__main__":
    summarize()
