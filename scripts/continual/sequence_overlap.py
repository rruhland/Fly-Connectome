"""Compare movement sequences in saved sessions. Read-only, never a readiness test."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import servo_profile as recordings
from .cross_axis import STEP


def windows(tape):
    """Columns are three consecutive increments across three joints."""
    if len(tape)<4:
        return np.empty((0,18),int),np.empty(0,int)
    time,u,q = map(lambda v:np.asarray(v,float),zip(*tape,strict=True))
    if (u.shape!=(len(time),3) or q.shape!=u.shape or not np.isfinite([u,q]).all()
            or not np.isfinite(time).all() or (np.diff(time)<=0).any()):
        raise ValueError('Expected time-ordered requests and encoder readings for three joints')
    requested = np.diff(np.rint(u/STEP),axis=0,prepend=np.zeros((1,3)))[:-1]
    actual = np.diff(np.rint(q/STEP),axis=0)
    def three(v):
        return np.lib.stride_tricks.sliding_window_view(v,3,axis=0).reshape(len(v)-2,-1)
    x,y = three(requested),three(actual)
    # Exclude windows crossing unusually short or long reads.
    valid = (np.diff(time)>=20)&(np.diff(time)<=50)
    good = np.lib.stride_tricks.sliding_window_view(valid,3).all(axis=1)
    ids = np.flatnonzero(good&np.any(x!=0,axis=1))
    return np.hstack([x[ids],y[ids]]).astype(int),ids+2


def compare(rows,bank):
    if len(bank)==0:
        raise ValueError('Reference needs active pitch movement with three continuous intervals')
    result = []
    for item in rows:
        nearby = np.max(abs(bank[:,:9]-item[:9]),axis=1)<=2
        both = nearby&(np.max(abs(bank[:,9:]-item[9:]),axis=1)<=2)
        result.append((bool(nearby.any()),bool(both.any())))
    return np.array(result,bool).reshape(-1,2)


def count(matches):
    return dict(windows=len(matches),requests=int(matches[:,0].sum()),both=int(matches[:,1].sum()))


def review(reference,session):
    known = {}
    for _,tape in reference:
        if tape:
            known[recordings.signature(tape)] = windows(tape)[0]
    if not known:
        raise ValueError('No reference movements')
    for key,tape in session:
        if not tape:
            continue
        token = recordings.signature(tape)
        bank = [x for k,x in known.items() if k!=token]
        if not bank:
            raise ValueError('Need a different reference movement for comparison')
        x,t = windows(tape)
        m = compare(x,np.vstack(bank))
        yield dict(id=key,all=count(m),opening=count(m[t<6]),later=count(m[t>=6]))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('session',type=Path)
    args = parser.parse_args()
    result = list(review(recordings.read(args.reference),recordings.read(args.session)))
    if not result:
        parser.error('No movements in the session')
    print(json.dumps(dict(notice=recordings.NOTICE,results=result),indent=2))
