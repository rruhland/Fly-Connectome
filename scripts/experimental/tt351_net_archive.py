"""Audit net contact between an actual receiver strike and its first landing."""
from collections import Counter
from pathlib import Path

from .tt4_transfer_trial import _hash, _read, _write


ROOT=Path("artifacts/tt351_net_archive")
WIDE=Path("artifacts/tt330_tracking_preparation/ordinary/reach/pooled-stock.json")
PRACTICE=Path("artifacts/tt340_middle_low_practice")


def inspect(shot):
    events=shot["events"]
    legs=shot["placements"]["delivered"]
    results=[]
    for leg in legs:
        contact=leg["near_contact"]
        paid=bool(leg["near_landed"])
        row=dict(id=shot["shot"]["id"],leg=leg["leg"],paid=paid,touched=contact is not None,
                 opponent_answered=bool(paid and any(x["leg"]==leg["leg"]+1 for x in legs)),net=False)
        if contact:
            start=events.index(contact)
            tail=events[start+1:]
            stop=next((j for j,e in enumerate(tail) if e["kind"] in
                       ("bounce","legal_return","point","let","timeout","contact")),len(tail))
            segment=tail[:stop]
            nets=[e for e in segment if e["kind"]=="net"]
            row["net"]=bool(nets)
            if nets:
                row.update(net_times=[e["time"] for e in nets],near_contact=contact["time"],
                           next_event=tail[stop] if stop<len(tail) else None)
        if paid and not contact:
            raise ValueError("Paid offer without a near contact")
        results.append(row)
    return results


def report(files):
    rows=[];sources={};seen=set()
    for file in files:
        d=_read(file);sources[str(file)]=_hash(file)
        for game in d["rows"]:
            ident=game["shot"]["id"]
            if ident in seen:raise ValueError("Duplicated release within analysis")
            seen.add(ident)
            receipt=inspect(game)
            if (sum(r["paid"] for r in receipt),len(receipt))!=(game["score"]["learner"],game["score"]["opponent"]):
                raise ValueError("Missing received ball or score")
            rows.extend(receipt)
    counts=Counter()
    for row in rows:
        counts["all_offers"]+=1
        for flag in ["paid","touched","net","opponent_answered"]:
            counts[flag]+=bool(row[flag])
        if row["net"]:
            counts["net_paid"]+=row["paid"]
            counts["net_answered"]+=row["opponent_answered"]
            counts["net_fault"]+=not row["paid"]
    return dict(releases=len(seen),sources=sources,counts=counts,net_cases=[r for r in rows if r["net"]])


def run():
    wide=_read(WIDE)
    files=[Path(f) for f in wide["inputs"]]
    if any(_hash(p)!=wide["inputs"][str(p)]["tape"] for p in files):raise ValueError("Changed 44-game cohort")
    work={"ordinary44":report(files)}
    if work["ordinary44"]["counts"]["all_offers"]!=wide["exposures"] or work["ordinary44"]["counts"]["paid"]!=wide["paid"]:
        raise ValueError("Wide denominators changed")
    for role in ["ordinary","mixed"]:
        work[role+"_practice8"]=report([PRACTICE/(role+"-live.json.gz")])
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ROOT/"results.json",dict(wide_cohort=_hash(WIDE),groups=work))
    print({k:(v["releases"],dict(v["counts"])) for k,v in work.items()})


if __name__=="__main__":
    run()
