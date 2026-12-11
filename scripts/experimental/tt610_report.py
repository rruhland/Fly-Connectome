"""Measure fidelity and speed including both wins and faults."""
from pathlib import Path
from . import tt610_fast_practice as grade
from .tt4_transfer_trial import _read, _write, _hash


def visibility():
    # Restrict equality to the common pre-impact trajectory and keep misses.
    rows = []
    for c in _read(grade.archive.PLAN)["practice"]:
        def read(j):
            z = _read(grade.archive.dest(c,j))
            hit = z["placements"]["delivered"][c["leg"]]["near_contact"]
            n = hit["step"]-z["cut"]["t"] if hit else 23
            return [s["x"] for s in z["public_suffix"][:n]]
        ref = read(0)
        for j in range(1,13):
            v = read(j)
            length = min(len(ref),len(v))
            equal = next((i for i in range(length) if ref[i]!=v[i]),length)
            rows.append((equal,length))
    return dict(pairs=len(rows),first_ten=sum(n>=10 for n,m in rows),through_last=sum(n==m for n,m in rows),
                until_two_before=sum(n>=m-2 for n,m in rows),min_length=min(m for n,m in rows))


def metrics(rows,role):
    actual = [r[role] for r in rows]
    correct = sum(y["legal"]==r["paid"] for y,r in zip(actual,rows))
    return dict(n=len(rows),correct=correct,
                false_win=sum(y["legal"]==1 and not r["paid"] for y,r in zip(actual,rows)),
                false_loss=sum(y["legal"]==0 and r["paid"] for y,r in zip(actual,rows)),
                unresolved=sum(y["legal"] is None for y in actual),
                matched_commands_through_contact=sum(y["exact_through_hit"] is True for y in actual),
                contacts=sum(y["exact_through_hit"] is not None for y in actual),
                cpu=sum(y["cpu"] for y in actual))


def main():
    p = _read(grade.PLAN)
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    cases = []
    for c in p["cases"]:
        z = _read(grade.ROOT/f'case-{c["index"]:02}.json.gz')
        assert z["protocol"]==_hash(grade.PLAN) and z["id"]==c["id"]
        assert [r["k"] for r in z["rows"]]==p["modes"]
        for r in z["rows"]:
            truth = _read(grade.archive.dest(c,r["k"]))
            assert truth["target"]["legal"]==r["paid"]
        cases.append(z)
    rows = [r for z in cases for r in z["rows"]]
    changes = [r for r in rows if r["k"]]
    results = dict(visibility=visibility(),prefix=sum(z["prefix"] for z in cases),
                   original_cpu=sum(r["full_cpu"] for r in rows),paid=sum(r["paid"] for r in rows),
                   live=metrics(rows,"live"),cached=metrics(rows,"cached"),changed=metrics(changes,"cached"))
    a,b,v = (results[k] for k in ("live","cached","changed"))
    results.update(advance=a["correct"]==a["n"] and v["correct"]>=.95*v["n"] and v["false_win"]<=1
                   and a["cpu"]>=2*b["cpu"])
    print(results)
    _write(grade.ROOT/"summary.json",dict(results,protocol=_hash(grade.PLAN),source=_hash(Path(__file__))))


if __name__=="__main__":
    main()
