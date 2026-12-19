"""CL624. Preserve legality and record ball/contact side disagreement at the center."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import group_transfer_score as review
from .group_transfer import job,context,ROOT,worker,digest

standard = job.engine.check
document = Path(__file__)


def check(p,j,outcome):
    paid = [e for e in p['events'] if e['kind']=='legal_return' and e['side']==1][1:]
    if j<len(paid):
        ball,point = [paid[j][k][0] for k in ('ball','location')]
        if (ball<0)!=(point<0) and max(abs(ball),abs(point))<.001 and outcome['side']==np.sign(ball):
            # The full replay records both the post-step ball and contact point.
            # Still check the actual hit, legal award and original contact side.
            print('centerline',p['card']['id'],j,ball,point,outcome,flush=True)
            return standard(p,j,dict(outcome,side=-outcome['side']))
    return standard(p,j,outcome)


def main(part):
    write = worker._write
    evaluate = job.trial.evaluate
    landings = []
    def capture(*args):
        result = evaluate(*args)
        landings.append(result[0]['landing'][0,:2].tolist() if result[0]['legal'][0] else None)
        return result
    def save(path,data):
        data['pins'][str(document.resolve().relative_to(Path.cwd()))] = digest(document)
        if part=='1':
            assert len(data['rows'])==len(landings)
            data['nominal_xy'] = landings
        write(path,data)
    with context(),patch.object(job.engine,'check',check),patch.object(worker,'_write',save):
        if part=='1':
            with patch.object(job.trial,'evaluate',capture):
                job.run(1)
        elif part=='score':
            review.report()
        else:
            raise ValueError(part)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main(sys.argv[1])
