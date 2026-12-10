"""Grade completed TT549 streams, preserving unknown old counts of camera exposures."""
from unittest.mock import patch
from . import tt549_signed_onset as D

_original_scores=D.census.scores


def scores(rows):
    if all('captures' in p for r in rows for p in r["points"]):
        return _original_scores(rows)
    # Old TT489/TT503 retention tapes contain actual signed controls/scores
    # but did not log image capture/write counters.
    x=_original_scores([dict(r,points=[dict(p,captures=p.get("captures",{})) for p in r["points"]]) for r in rows])
    for k in ('exposures_even','exposures_odd','new_odd_selected'):
        x[k]=None
    x['old_capture_counts_not_archived']=True
    return x


if __name__=='__main__':
    with patch.object(D.census,'scores',scores):
        D.report()
