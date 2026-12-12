"""Audit the recorded fallback when camera loss precludes a final movement choice."""
import sys
from unittest.mock import patch
import numpy as np
from . import tt806_intercept_games as D
from .tt4_transfer_trial import _read,_write,_hash

C,M,P,G,X = D.C,D.M,D.P,D.G,D.X
verify_original,resolve_original = C.verify,M.resolve
ABSENT = dict(no_finish=True,clock=None)


class AuditMotion(C.Motion):
    def step(self,j,x,q,prev,ref,limits):
        u = super().step(j,x,q,prev,ref,limits)
        # No readout means there is no timing target and no update. Preserve
        # the actual optical drive and the missing value in the native record.
        if self.choice is None and j==10 and x is None and self.clock is None:
            self.choice = ABSENT.copy()
        return u


def accounting(g):
    pts = []
    for p in g['points']:
        credit = []
        for w,c in zip(p['windows'],p['credit'],strict=True):
            if c['eligibility'] is None:
                assert len(w['ticks'])>10
                assert all(t['x'] is None for t in w['ticks'][6:11])
                c = dict(c,eligibility=ABSENT.copy())
            credit.append(c)
        pts.append(dict(p,credit=credit))
    return dict(g,points=pts)


def verify(g,m,mem,live=False):
    # The original verifier retains the command, activation, digest and
    # award checks. Its reporting expects a dictionary for each choice.
    with patch.object(C,'Motion',AuditMotion):
        return verify_original(accounting(g),m,mem,live)


def resolve(name,i):
    z,g = resolve_original(name,i)
    return z,accounting(g)


def reason(p):
    # A separation can be logged after the point at the same native step.
    point, = [e for e in p['events'] if e['kind']=='point']
    return point['reason']


def geometry(games):
    # As TT708, locating the point directly for terminal errors.
    rows = []
    for s in games:
        count = 0
        for p in s['points']:
            outcomes = C.rally_outcomes(p['events'])
            placed = [d for d in p['placements']['delivered'] if d['near_bounce']]
            landed = [e['location'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1][1:]
            assert len(landed)==sum(e['legal'] for e in outcomes)
            for j,(e,d) in enumerate(zip(outcomes,placed,strict=True)):
                assert bool(d['near_landed'])==e['legal']
                line = d['receive_line']
                rows.append(dict(first=count==0,feed=j==0,exposure=p['card']['exposure'],legal=e['legal'],
                    touch=bool(d['near_contact']),error=None if e['legal'] else reason(p),
                    landing=landed[j][0] if e['legal'] else None,depth=landed[j][1] if e['legal'] else None,
                    vx=d['near_bounce']['velocity'][0],lane=d['observed_lane'],
                    x=line['xyz'][0] if line else None,z=line['xyz'][2] if line else None,
                    speed=float(np.linalg.norm(line['velocity'])) if line else None))
                count += e['legal']
        assert s['complete'] and count==s['returns']
    assert sum(r['first'] for r in rows)==len(games)
    groups = dict(all=rows,opening=[r for r in rows if r['first']],restart=[r for r in rows if r['feed'] and not r['first']],
                  following=[r for r in rows if not r['feed']])
    for g in ('compact','lateral'):
        groups[g] = [r for r in rows if r['exposure']==g]
        groups[g+'_follow'] = [r for r in groups[g] if not r['feed']]
    return {k:D.A.R.geo.describe(v) for k,v in groups.items()}


def report():
    with patch.object(M,'resolve',resolve),patch.object(D.A.R.geo,'study',geometry):
        D.report()
    fallbacks = []
    for name in D.NAMES:
        for i in range(24):
            z,g = resolve_original(name,i)
            for j,p in enumerate(g['points']):
                for k,c in enumerate(p['credit']):
                    if c['eligibility'] is None:
                        fallbacks.append(dict(panel=name,i=i,j=j,k=k,legal=c['legal'],
                                              event=p['events'][-1].get('reason')))
    _write(D.ROOT/'fallback.json',dict(protocol=_hash(D.PLAN),report=_hash(D.ROOT/'summary.json'),
                                      verifier=_hash(D.Path(__file__)),fallbacks=fallbacks))


if __name__=='__main__':
    cmd = sys.argv[1]
    with (P.M.context(),P.C.context(),D.context(),M.context(),X.context(),
          patch.object(G,'Movement',C.Motion),patch.object(C,'verify',verify)):
        if cmd=='report':
            report()
        else:
            M.run(cmd,D.NAMES.index(cmd))
