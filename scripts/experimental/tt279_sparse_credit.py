"""Counterfactual return-group retention and archived dose on two TT279 diagnoses."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import tt279_wing_memory_cause as base, tt37_joint_report as referee
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import identical, load_rows


PLAN = base.ROOT / "sparse-protocol.json"
GUARD = base.ROOT / "guard-plan.json"
RESULT = base.ROOT / "sparse-results.json"
PROOF = base.ROOT / "sparse-native.json"
ROLES = ("issued-only", "issued-evict", "without-issued", "slate-only", "slate-evict")
DOSES = (12, 24, 36)


def tags():
    issued, slate = set(), set()
    closing = _read(base.ROOT / "after.json.gz")
    for row in closing["rows"]:
        contact = row["placements"]["delivered"][0]["near_contact"]
        until = round(contact["time"] * 60 + 1)
        for t in row["tt279_trace"]:
            if t["tick"] > until:
                continue
            for candidate in t["lookup"]:
                slate.update(_earned(candidate["matches"]))
            latest = t["lineage"][-1] if t["lineage"] else {}
            if latest.get("kind") == "retrieval":
                issued.update(_earned(latest["prior"]["matches"]))
    if not 0 < len(issued) < len(slate):
        raise ValueError("No larger observed candidate slate")
    return issued, slate


def _earned(rows):
    return {tuple(r["tag_values"]) for r in rows if r["population"] == "TT275-earned"}


def seal():
    protocol = base.checked()
    old, new, n, _, s1 = base.split()
    issued, slate = tags()
    direct = [x for x in new[-n:] if x[-1] in issued]
    extended = [x for x in new[-n:] if x[-1] in slate]
    if (not 0 < len(direct) < len(extended) <= n // 2
            or {x[-1] for x in direct} != issued or {x[-1] for x in extended} != slate):
        raise ValueError("Observed local credit closure exceeds the bounded retention experiment")
    variants = (old[len(direct):] + direct, old[len(direct):],
                [x for x in new if x[-1] not in issued],
                old[len(extended):] + extended, old[len(extended):])
    sources = {}
    for role, retained in zip(ROLES, variants, strict=True):
        path, doc = base.membership(role, retained, s1, parent="postselected TT275 native reward groups")
        sources[role] = dict(path=str(path), rows=len(retained), sha256=_hash(path),
                             bank_sha256=doc["checkpoint_sha256"])
    doses = {}
    for dose in DOSES:
        path = base.lesson.ROOT / f"practice-{dose}.json.gz"
        cohort = _read(path)
        k = sum(r["planner"].get("credited_fragments", 0) for r in cohort["rows"])
        actual = load_rows(path)
        expected = old[k:] + [x for x in new[-n:] if x[-1][1] <= s1 - (40 - dose)]
        if (dose != len(cohort["rows"]) or cohort["carry_sha256"] != _hash(base.BASE)
                or any(not identical(x, y) for x, y in zip(actual, expected, strict=True))):
            raise ValueError("Intermediate real practice identity failed")
        doses[f"dose-{dose}"] = dict(path=str(path), rows=len(actual), inserted=k, sha256=_hash(path),
                                     bank_sha256=_hash(base.bank(path)))
    excluded = {c["id"] for c in protocol["assessment"]}
    archive = base.lesson.ROOT / "probe-plan.json"
    guard = [c for c in _read(archive)["assessment"] if c["id"] not in excluded]
    if {c["id"] for c in guard} & excluded or len(guard) != 14:
        raise ValueError("Expected the disjoint remaining 14 archived TT275 probe releases")
    guard_doc = dict(assessment=guard, scope="Archive guards not used to nominate memory groups. Not a new cohort.",
                     treatment="smallest successful on both diagnosis arrivals, else omit guard", made_before="sparse trials")
    pinned = (base.PLAN, base.SUMMARY, base.ROOT / "after.json.gz", archive,
              Path(__file__).resolve().relative_to(Path.cwd()))
    design = dict(assessment=protocol["assessment"], sources=sources, doses=doses,
                  withheld_guard=guard_doc,
                  pinned={str(p): _hash(p) for p in pinned},
                  issued=[list(t) for t in sorted(issued)], slate=[list(t) for t in sorted(slate)],
                  new_rows=dict(issued=len(direct), slate=len(extended)), cap=base.FOLLOW,
                  scope="Keep whole earned return groups, not synthetic trajectories. `issued-only` and `slate-only` "
                        "use ordinary FIFO replacement of the same number of old rows, their paired `evict` controls "
                        "delete just those old rows. `without-issued` deletes only nominated new rows from the real "
                        "full learned bank. Freeze all roles. The issued group test precedes the single conditional "
                        "slate extension. Earliest observed dose is not a minimum over untested doses. Guard the "
                        "smaller winning membership on archived other openings only; no whole-game transfer claim.")
    for path, doc in ((PLAN, design), (GUARD, guard_doc)):
        if path.exists() and _read(path) != doc:
            raise ValueError("Refusing to alter sealed sparse assignment")
        _write(path, doc)


def checked():
    base.checked()
    p = _read(PLAN)
    if (p["withheld_guard"] != _read(GUARD)
            or any(_hash(Path(k)) != v for k, v in p["pinned"].items())):
        raise ValueError("Changed sparse assignment or guard")
    for d in {**p["sources"], **p["doses"]}.values():
        path = Path(d["path"])
        if _hash(path) != d["sha256"] or _hash(base.bank(path)) != d["bank_sha256"]:
            raise ValueError("Changed retention membership")
    return p


def receipt(role, p):
    doc = _read(base.ROOT / f"{role}.json.gz")
    if role.startswith("guard-"):
        expected = p["withheld_guard"]["assessment"]
        source = p["sources"][role[6:]]
        cap = base.PROBE_CAP
    else:
        expected = p["assessment"]
        source = {**p["sources"], **p["doses"]}[role]
        cap = base.FOLLOW
    if (doc["cards"] != expected or len(doc["rows"]) != len(expected) or doc["cap"] != cap
            or doc["carry_sha256"] != source["sha256"]):
        raise ValueError(f"Unexpected execution for {role}")
    return doc


def selected(role, p):
    return all(base.issued_summary(row)["answered"] for row in receipt(role, p)["rows"])


def run():
    p = checked()
    for role in (*ROLES[:3], *p["doses"], *ROLES[3:]):
        if role in ROLES[3:] and selected("issued-only", p):
            break
        source = {**p["sources"], **p["doses"]}[role]
        base.run_role(role, source=Path(source["path"]), capacity=source["rows"], trace=False)
    choice = next((r for r in ("issued-only", "slate-only") if selected(r, p)), None)
    if choice:
        source = p["sources"][choice]
        base.run_role("guard-" + choice, source=Path(source["path"]), capacity=source["rows"],
                      plan=GUARD, cap=base.PROBE_CAP, trace=False)
    report(p, choice)


def first(row):
    return next(iter(row["placements"]["delivered"]), None)


def guard_report(doc):
    records = []
    for c, row in zip(doc["cards"], doc["rows"], strict=True):
        pair = [base.source_record(k, c["id"])[1] for k in base.KNOWN] + [row]
        opens = [first(r) for r in pair]
        matches = all(opens) and len({base.incoming(r) for r in pair}) == 1
        records.append(dict(id=c["id"], same_actual_opening=bool(matches),
                            sectors=[x["selected_sector"] if x else None for x in opens],
                            touched=[bool(x and x["near_contact"]) for x in opens],
                            paid=[bool(x and x["near_landed"]) for x in opens],
                            controls=[len(r["actions"]) for r in pair]))
    return dict(column_order=["before", "after", "guard"], records=records,
                exact=sum(r["same_actual_opening"] for r in records),
                all_paid=[sum(r["paid"][i] for r in records) for i in range(3)],
                any_unmatched_pay=[r["id"] for r in records if not r["same_actual_opening"] and any(r["paid"])])


def report(p, choice):
    roles = [k for k in (*ROLES, *p["doses"]) if (base.ROOT / f"{k}.json.gz").exists()]
    rows = {}
    for role in roles:
        d = receipt(role, p)
        rows[role] = [dict(id=c["id"], **base.issued_summary(r),
                           first_action_difference_vs_original={k: base.first_diff(r, base.source_record(k, c["id"])[1])
                                                                for k in base.KNOWN})
                      for c, r in zip(d["cards"], d["rows"], strict=True)]
    guard = guard_report(receipt("guard-" + choice, p)) if choice else None
    _write(RESULT, dict(protocol=_hash(PLAN), selected=choice, diagnosis=rows, archive_guard=guard))
    for k, v in rows.items():
        print("TT279", k, [(r["id"], r["paid"], r["answered"]) for r in v], flush=True)
    print("TT279 guard", guard, flush=True)


def replay():
    p = checked()
    result = _read(RESULT)
    if result["protocol"] != _hash(PLAN):
        raise ValueError("Untrusted diagnosis selection")
    choice = result["selected"]
    if choice is None:
        return
    doc = receipt(choice, p)
    checked_rows = []
    for card, row in zip(doc["cards"], doc["rows"], strict=True):
        a = process_time()
        with patch.object(referee, "arena", base.lesson.FAR.arena):
            proof = referee.replay_case(doc["ready"], "random", card, row)
        if proof["event_sha256"] != digest_json(row["events"]) or proof["clearance"]["penetration_samples"]:
            raise ValueError("Sparse new trajectory failed independent full native referee or CAD")
        checked_rows.append(dict(cpu_s=process_time()-a, **proof))
    _write(PROOF, dict(protocol=_hash(PLAN), challenge=choice,
                       source_sha256=_hash(base.ROOT / f"{choice}.json.gz"), checked=checked_rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "run", "replay"))
    globals()[parser.parse_args().stage]()
