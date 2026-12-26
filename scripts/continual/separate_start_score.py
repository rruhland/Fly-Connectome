"""CL1242. Check the exact source split, channel assignment and all decisions."""
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import separate_start as run, personal_start_score as audit
from .separate_start import arm,ROOT,ROLES


def independently():
    # Select by ID independently of the session reader and training filter.
    logs = arm.logs
    raw = logs.recorded().splitlines()
    subset = '\n'.join([raw[0]]+[line for line in raw[1:] if int(line.split(',')[0])>50
                                 and int(line.split(',')[0])!=56])+'\n'
    assert tuple(k for k,_ in logs.read(StringIO(subset)))==run.IDS
    with patch.object(logs,'recorded',lambda:subset):
        return solve()


solve = audit.independently
verify_base = audit.verify


def verify(g):
    old = audit.original.panel.continuous.dense
    def dense(history,arms):
        if history[0]['role']=='wrong':
            mean = np.asarray(arms['broad']['mean']).reshape(3,8)
            arms = dict(arms,broad=dict(arms['broad'],mean=mean[[1,2,0]].ravel()))
        return old(history,arms)
    with patch.object(audit.original.panel.continuous,'dense',dense):
        return verify_base(g)


def main():
    report = audit.earlier.report
    def pinned(trial,roles,verify,files,*args):
        files.update({Path(__file__),Path(run.old.__file__)})
        report(trial,roles,verify,files,*args)
    with (patch.multiple(audit,run=run,ROLES=ROLES,ROOT=ROOT,independently=independently,verify=verify),
          patch.object(audit.earlier,'report',pinned)):
        audit.main()


if __name__=='__main__':
    main()
