"""CL1759 diagnostic. Attribute the learned drive's effects to early or later writes.

No fitting or search. Keep all estimates active in the four combinations of
ordinary and learned feedback, using CL1680's first optical revision to split
the two portions. These replays test the source of the observed trade-off.
"""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import lift_archive_contacts as contacts
from .lift_archive_contacts import extra, fit, rule, screen, films

OUT = fit.ROOT/"exchange.json.gz"
ROLES = ("base", "full", "before", "after")


def splice(x, weights, index):
    if not 0 <= index <= len(x):
        raise ValueError("Expected the first revised optical read or end")
    terms = fit.rates(x, np.stack((np.zeros_like(weights), weights, weights, weights)))
    terms[2, index:] = terms[0, index:]
    terms[3, :index] = terms[0, :index]
    return terms


def reissue(study, play, sim, e, p, x, state, gains, r, doc):
    base = study.base
    k, end = e["r"]["start"], e["stop"]
    a = e["cut"]-k if k is not None else 0
    use = rule.policies(state, gains)[1]
    modes = splice(x, use, a)
    bank = np.repeat(state[None], len(modes), axis=0)
    u, q = play(p, e, modes, bank)
    fit.check(base, e, u)
    np.testing.assert_array_equal(u[:2, :, 1:4], np.asarray(r["pitch"])[doc["indices"]])
    np.testing.assert_array_equal(u[[0, 1], :e["cut"]], u[[3, 2], :e["cut"]])
    n = fit.grades(base, sim, p, e, u, range(-6, 7))
    np.testing.assert_array_equal(n[..., :2], np.asarray(r["phases"])[..., doc["indices"]])
    movement = []
    for t in u:
        m = base.run.audit.motion(p, t, k, end) if k is not None else None
        if m and end == len(t):
            m["hold_deg"] = None
        movement.append(m)
    return dict(seed=doc["seed"], condition=doc["condition"], panel=doc["panel"],
                offer=doc["offer"], group=r["group"], active=k is not None,
                fast=doc["fast"], indices=list(range(4)), phases=n, motion=movement,
                first=[study.ref.compare_prefix(i, 0, k, end, u, q) for i in range(len(u))],
                cut=a, pitch=u[:, :, 1:4].astype(int))


def samples(study, assignment, files):
    prior, more = screen.read(screen.RESULTS), screen.read(extra.OUT)
    source, records = screen.read(films.OUT), screen.read(contacts.OUT)
    for archive in (prior, more, source, records):
        assert study.base.src.pins(list(map(Path, archive["pins"]))) == archive["pins"]
    changes = iter(records["rows"])
    for entry, row in zip(fit.records(study, files, False), prior["rows"], strict=True):
        item = next(changes)
        assert item["seed"] == row["seed"] and item["condition"] == "discovery"
        yield *entry[:-1], row, item
    stream = extra.examples(study, assignment, files, study.source.learned(), source["rows"])
    for (cond, panel, *entry), row, item in zip(stream, more["rows"], changes, strict=True):
        assert row["seed"] == item["seed"] and cond == row["condition"] == item["condition"]
        yield *entry, row, item


def main():
    from . import strike_lookup as study, delay_readout as assignment
    base = study.base
    cpu = base.run.audit.archive.cpu_time
    files = [Path(__file__), Path(contacts.__file__), Path(extra.__file__), Path(rule.__file__),
             Path(assignment.__file__), contacts.OUT, films.OUT, extra.OUT, screen.RESULTS, fit.FIT]
    gains = rule.load()
    with base.fit.runtime() as (play, sim):
        rows = [reissue(study, play, sim, e, p, x, state, gains, r, doc)
                for e, p, x, state, r, doc in samples(study, assignment, files)]
    with patch.object(screen, "ROLES", ROLES):
        stats = {k: screen.totals([r for r in rows if r["condition"] == k])
                 for k in ("discovery", "original", "fast", "slow")}
    fit.write(OUT, dict(rows=rows, roles=ROLES, stats=stats, pins=base.src.pins(files), cpu=cpu()))
    print(cpu())


if __name__ == "__main__":
    main()
