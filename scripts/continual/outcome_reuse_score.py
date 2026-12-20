"""CL680. Contrast outcome-specific memories with and without balancing counts."""
from pathlib import Path
from unittest.mock import patch
from . import outcome_reuse as job,practice_weight_score as proof
from .outcome_reuse import ROOT,ROLES,digest,worker


def summary(rows):
    scores = {k:[r[k]['flights'] for r in rows] for k in ('practice',*ROLES)}
    tests = {k:proof.compare(rows,a,b) for k,a,b in [
        ('all','success','miss'),('matched','last','fault'),
        ('acquired','success','practice'),('specific','success','pooled')]}
    passed = tests['all']['passed'] and tests['matched']['passed']
    for row in rows:
        # The shared audit also verifies the earlier CL677 full-history reference.
        row['cl677_full'] = row.pop('full')
        for k in ROLES:
            row[k]['vs_cl677_full'] = row[k].pop('vs_full')
    return dict(scores=scores,totals={k:sum(v) for k,v in scores.items()},tests=tests,replicated=passed,
                acquired=all(v['passed'] for v in tests.values()))


def report():
    write = worker._write
    def finish(path,d):
        d['pins'][str(Path(proof.__file__).resolve().relative_to(Path.cwd()))] = digest(proof.__file__)
        write(path,d)
    with patch.multiple(proof,ROOT=ROOT,job=job,ROLES=ROLES,summary=summary),patch.object(worker,'_write',finish):
        proof.report()


if __name__=='__main__':
    report()
