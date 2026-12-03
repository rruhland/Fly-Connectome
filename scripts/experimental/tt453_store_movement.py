"""Store only observed camera, joints, issued commands and official scores from the acquired stroke."""
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt453_transfer as study
from .tt4_transfer_trial import _read, _write
from .tt19_view_full_game import digest_json


def store():
    r=study.r
    d=_read(r.prior.ROOT/"development/entry.json.gz")
    card,source=next((c,row) for c,row in zip(d["cards"],d["rows"],strict=True) if c["id"]==15627)
    receipt=next(z for z in _read(r.ROOT/"factor.json.gz")["rows"] if z["id"]==15627)
    tree,actions,groups=study.paid.corpus()
    _,late=study.acquired()
    estimates=[]
    observed=r.MP.observed
    def watch(eye,tick,image,q):
        x=observed(eye,tick,image,q)
        estimates.append((tick,None if x is None else np.asarray(x).tolist(),q.tolist()))
        return x
    with (r.L.coach(r.L.draw,Counter()),r.L.h.old.base.native.driver.enabled(),r.MP.centered(d["ready"]),
          closing(r.L.OP.arena()) as arena, patch.object(r.MP,"observed",watch),
          patch.object(r,"action",study.paid.feedback(tree,actions,groups,*late))):
        resources=r.MP.resources(arena)
        with closing(resources[0]):
            row=r.point(arena,resources,card,source,np.zeros(5),full=True)
    assert row["actions"]==receipt["variants"]["prior_only"]["actions"]
    assert row["events"]==receipt["variants"]["prior_only"]["events"]
    assert len(estimates)==len(row["tape"]) and row["powered"]
    public_scores=[(event["time"],event["side"]) for event in row["full_events"] if event["kind"]=="legal_return"]
    _write(r.ROOT/"earned-public-movement.json.gz",dict(source=15627,
           inputs=["camera_ball_position_and_velocity","encoders"],actions=row["tape"],
           observation=estimates,score=public_scores,action_sha256=digest_json(row["tape"]),
           official_own=row["own"],official_far=row["far"]))


if __name__=="__main__":
    store()
