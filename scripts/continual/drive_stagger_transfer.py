"""CL1900. Native transfer check for a single demonstrated correction."""
from pathlib import Path
import sys

import numpy as np

from . import drive_stagger_memory as memory, drive_stagger_teacher as teacher
from .drive_stagger_teacher import lab, read, pins, digest, cpu, study, policy, grid, PREFIX, HEIGHTS
from .after_bounce import early

PLAN = policy.ROOT/'TRANSFER.md'
LOCK = 'abe18e0c7ad1cfbfa8630c61e8e2a4abb78aaa37f68d2080df619533c22f854e'
OUT = policy.ROOT/'transfer.json.gz'


def sample(search):
    donor, = [r for r in search['rows'] if r['i'] == 20]
    params = np.vstack([h['x'] for h in donor['history']])
    return donor['f'], params[donor['choices'][1]]*teacher.SCALE


def fork(case, row, tapes, limits, proof):
    s, p, at, _, _ = case
    ref = np.asarray(p['obs'][at][3][:5])
    rec = dict(wins=[], hits=[], approach=[], measured=[], tapes=[], departures=[])
    for rounded in (False, True):
        x = np.stack([grid.quantize(ref, limits, tape) for tape in tapes]) if rounded else tapes
        rec['tapes'].append(x.tolist())
        for mm in HEIGHTS:
            count = 4 if mm == 0. else 2
            out, q, steps = proof(s, x[:count], mm)
            assert min(steps) > PREFIX and (q[:, :PREFIX+1] == q[:1, :PREFIX+1]).all()
            rec['wins'].append(out['legal'].astype(bool).tolist())
            rec['hits'].append((out['approach'][:, 18] == 1).tolist())
            rec['approach'].append(np.where(np.isfinite(out['approach']), out['approach'], None).tolist())
            rec['departures'].append(np.where(np.isfinite(out['exit']), out['exit'], None).tolist())
            if mm == 0.:
                if not rounded:
                    lab.verify(row, out, q, steps, 0)
                rec['measured'].append([v[:n].tolist() for v, n in zip(q, steps)])
    return rec


def run():
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {Path(__file__), Path(memory.__file__), PLAN, teacher.OUT}
    cases, old = lab.inputs(files)
    search = read(teacher.OUT)
    assert all(digest(k) == v for k, v in search['pins'].items())
    key, delta = sample(search)
    rows = []
    with lab.court(files, old) as (limits, proof, checks):
        for row, case in zip(old['rows'], cases, strict=True):
            s, p, at, req, _ = case
            f = early(req['choice']['f'], req['revision'])
            np.testing.assert_array_equal(f, row['early'])
            dist, x = memory.retrieve(key, delta, f, s['proposal'], limits)
            entry = dict(i=row['i'], j=row['j'], shared=row['shared'], base=row['wins'][0][0],
                         dist=dist, f=f.tolist())
            if x is not None:
                entry.update(fork(case, row, x, limits, proof))
                print(row['i'], row['j'], dist, entry['wins'][10],
                      np.array([a[:2] for a in entry['wins']]).sum(0), cpu(), flush=True)
            rows.append(entry)
    study.save(OUT, dict(rows=rows, checks=sum(checks), cpu=cpu(), pins=pins(files), heights=HEIGHTS))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
