"""Verify the handoff records against the public teaching prefix and official results."""
import numpy as np

from .tt603_finish import A, ROOT, PLAN, ROLES, _hash, _read, _write, archive, digest_json, usable
from pathlib import Path


def report():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
        raise ValueError("Changed input")
    training = [_read(Path(f)) for f in p["train"]]
    successful = [z for z in training if usable(z) and z["graded"]["legal"]]
    tied = sum(A.receipts.compare(z["original"], z["graded"]) == 0 for z in successful)
    rows = []
    output = dict(protocol=_hash(PLAN), training=len(training), paid_sources=len(successful), ties=tied)
    seconds = 0.
    for c in p["held"]:
        z = _read(archive.output(c, "half"))
        idx = c["id"]
        summary = _read(ROOT/f"{idx}.json")
        seconds += summary["cpu"]
        row = dict(original=z["original"], coach=z["graded"])
        cue = z["cut"]["t"]
        n = p["cut"]
        starts = []
        for role in ROLES:
            rec = _read(ROOT/f"{idx}-{role}.json.gz")
            grade = A.receipts.pair_result(rec,c["leg"])
            if not (rec["protocol"] == output["protocol"] == summary["protocol"]
                    and rec["scorable"] and rec["target"] == grade
                    and grade["incoming"] == c["arrived"] and rec["role"] == role
                    and rec["actual_suffix"][:n] == z["actions"][cue:cue+n]):
                raise ValueError(f"Invalid receipt {idx} {role}")
            for key in grade:
                assert summary["roles"][role][key] == grade[key]
            starts.append(digest_json([{k:s[k] for k in ("x","q","ref","t")}
                                       for s in rec["public_suffix"][:n+1]]))
            row[role] = grade
        if len(set(starts)) != 1:
            raise ValueError("Unmatched public observation through handoff")
        rows.append(row)
    output.update(cpu_s=seconds, tested=len(rows), scores={})
    for role in rows[0]:
        legal = np.array([r[role]["legal"] for r in rows])
        previous = np.array([r["original"]["legal"] for r in rows])
        drop = np.array([r["drop"]["legal"] for r in rows])
        output["scores"][role] = dict(legal=int(legal.sum()),
            repaired=int(sum(legal & ~previous)), retained=int(sum(legal & previous)),
            answered=sum(r[role]["powered"] for r in rows),
            next_paid=sum(r[role]["next_legal"] is True for r in rows),
            next_offered=sum(r[role]["next_legal"] is not None for r in rows),
            gain_vs_drop=int(sum(legal & ~drop)), loss_vs_drop=int(sum(~legal & drop)))
    _write(ROOT/"results.json", output)
    print(output)


if __name__ == '__main__':
    report()
