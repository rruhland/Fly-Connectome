"""CL1291. Rebuild real detections and verify each deadline intervention."""
from pathlib import Path
from unittest.mock import patch

from . import last_read as run, reacquire_play_score as review
from .reacquire_play_score import parent,base


def verify(g):
    with patch.multiple(parent,run=run,ROLES=run.ROLES):
        return parent.verify(g)


def check(row,mode):
    with patch.object(review.run,'ROLES',(*run.ROLES,*run.recovery.ROLES)):
        outcome = review.check(row,mode)
    if row['role'] in run.ROLES:
        changes = {e['stamp']:e for e in row['reacquired']}
        for t in row['trace']:
            for i,(stamp,_) in enumerate(t['obs']['frames']):
                if stamp in changes:
                    assert i==len(t['obs']['samples'])-1
                    assert t['obs']['now']-changes.pop(stamp)['previous']>.120
                    assert not any(t['obs']['samples'][:i])
        assert not changes
    return outcome


def main():
    refs = dict(ball=run.recovery.outage,stall=run.recovery.outage,online=run.previous,
                returned=run.recovery,resumed=run.recovery,clear=run.recovery)
    modes = dict(run.MODES,**run.recovery.MODES,ball='ball',stall='stall')
    base.report(run,verify,{Path(__file__)},refs,modes,check)


if __name__=='__main__':
    main()
