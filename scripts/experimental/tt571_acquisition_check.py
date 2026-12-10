"""Count real repairs and validate native branch controls against their independent source tape."""
from collections import Counter
from pathlib import Path

from . import tt571_actuated_course as course
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash


def check():
    plan=course.check()
    rows=[]
    for case in plan["acquisition"]:
        index=case["index"]
        source=_read(Path(case["origin"]))["points"][case["point"]]
        human="own_half" if case["archived"]=="net" else case["archived"]
        delivered=source["placements"]["delivered"][case["leg"]]
        hit=delivered["near_contact"]
        net=bool(human=="own_half" and hit and any(e["kind"]=="net" and e["time"]>=hit["time"] for e in source["events"]))
        branches={m:_read(course.fpath(case,m)) for m in course.MODES}
        usable=all(z["scorable"] for z in branches.values())
        r=dict(id=case["id"],index=index,origin=case["origin_role"],width=case["width"],group=case["group"],
               enrolled=human,source_own_half_via_net=net,usable=usable)
        rows.append(r)
        if not usable:
            continue
        a=branches["zero"]
        if len({digest_json(q["cut"]) for q in branches.values()})!=1:
            raise ValueError("Different public decision inputs across branches")
        if any(q["target"]["incoming"]!=case["arrival"] for q in branches.values()):
            raise ValueError("Originating physical flight changed")
        t=a["cut"]["t"]
        if digest_json(source["actions"][:t])!=a["cut"]["prefix"]:
            raise ValueError("Incorrect recorded prefix")
        r["target_paid"]={m:z["target"]["legal"] for m,z in branches.items()}
        r["following_paid"]={m:z["target"]["next_legal"] for m,z in branches.items()}
        if "tt553" in case["origin_role"]:
            n=len(a["actual_suffix"])
            if a["actual_suffix"]!=source["actions"][t:t+n] or a["events"]!=source["events"][:len(a["events"])]:
                raise ValueError(f"Zero failed to reproduce archived direct play on {case['id']}")
            r["archived_stock_controls_reproduced"]=n
        r["changed_current"]=int(any(v!=r["target_paid"]["zero"] for v in r["target_paid"].values()))
        r["forks"]=[]
        for j,seed in enumerate(case["futures"],1):
            if sum(q["target"]["powered"] for q in branches.values())<2:
                continue
            family={}
            for m in course.MODES:
                alt=_read(course.fpath(case,m,j))
                if (not alt["scorable"] or alt["target"]["legal"]!=branches[m]["target"]["legal"]
                        or alt["target"]["incoming"]!=case["arrival"] or alt["future_seed"]!=seed):
                    raise ValueError("Future fork changed already issued/earned current return")
                following=course.receipts.pair_result(alt,case["leg"]+1)
                family[m]=dict(next_legal=alt["target"]["next_legal"],
                               actual_following_incoming=following["incoming"] if following else None)
            r["forks"].append(family)
    summaries={}
    for group in ("chronological","balanced"):
        cases=[r for r in rows if r["group"]==group and r["usable"]]
        counts=Counter()
        for r in cases:
            paid=r["target_paid"]
            if not paid["zero"]:
                counts["zero_missed"]+=1
                counts["exactly_rescued_by_either"]+=int(any(paid.values()))
            else:
                counts["zero_paid"]+=1
                counts["spoiled_by_at_least_one_alternative"]+=int(not all(paid.values()))
            counts["old_stock_native_clocks"]+=r.get("archived_stock_controls_reproduced",0)
            counts["old_stock_native_windows"]+=int("archived_stock_controls_reproduced" in r)
        summaries[group]=dict(n=len(cases),counts=dict(counts))
    out=dict(protocol_sha256=_hash(course.PLAN),rows=rows,summaries=summaries)
    _write(course.ROOT/"independent-acquisition-check.json",out)
    print(summaries)


if __name__=="__main__":
    check()
