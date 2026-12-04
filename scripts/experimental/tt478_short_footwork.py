"""Opt-in native far footwork for forecast short shots without a committed stroke."""
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from . import tt463_reactive_repair as base, tt467_defensive_reply as defense
from .tt29_partner_fast import NetRescuePracticePartner as Native

PROFILE="tt478-attained-short-footwork-v1"
P=base.plant
PREP_RATE_S=.065
PREP_HEIGHT=1.115
FORECAST_HORIZON=1.36


@dataclass
class Preparation:
    last: float = -10.
    goal: np.ndarray | None = None
    updates: int = 0
    reported: bool = False
    tried_net: bool = False
    tried_bounce: bool = False


def short_goal(path,half_width):
    # Explicitly post-legal-first-bounce native knots. Do not plan for an
    # unplayed or near-side bounce. The paddle shades above the predicted ball.
    if len(path)<10:
        return None
    y=path[0,2];vy=path[0,5]
    if not (.045<=y<=.44 and .25<=vy<=2.05 and abs(path[0,1])<=half_width+.01):
        return None
    short=path[(path[:,2]<.95)&(path[:,3]>=.838)&(path[:,3]<=1.025)]
    if len(short)<5:
        return None
    k=short[np.argmax(short[:,3])]
    return np.array([np.clip(k[1],-half_width-.012,half_width+.012),
                     np.clip(k[2]+.067,.16,.88),PREP_HEIGHT]),k[:7]


def attained_plan(p,a,s,why,log):
    # Reuse the established native same-target collisions and, only when
    # unavailable, the exact legal-bounce and timed-arm defensive certificate.
    if p.stroke is not None or a.velocity[1]<=.20:
        return
    c=a.data.qpos[p.qpos:p.qpos+3].copy()
    v=a.data.qvel[p.qvel:p.qvel+3].copy()
    t=float(a.data.time)
    yes,note=base.same_aim(p)
    if not yes:
        other=defense.choose(p)
    else:
        other=None
    log.append(dict(mode="attained_short_replan",leg=len(p.requests)-1,time=t,
                    reason=why,position=c.tolist(),velocity=v.tolist(),
                    incoming=a.ball.tolist(),accepted=p.stroke is not None,
                    original_aim=yes,same_aim_audit=note,defensive=other))
    if p.stroke is not None:
        q=a.data.qpos[p.qpos:p.qpos+7];dq=a.data.qvel[p.qvel:p.qvel+6]
        P._drive(a.data.xfrc_applied[p.body],q,dq,t,p.impact.dt,p.stroke,p.home,p.home_quat)


@contextmanager
def enabled(audit):
    """Only adjusts the far physical carriage, with the same referee/near actor."""
    attempts={};ordinary=[]
    with base.enabled(ordinary):
        prior=Native.advance
        def move(p):
            a=p.arena
            net_was=p.pending_net
            i=len(ordinary)
            prior(p)
            audit.extend(ordinary[i:])
            if (a._last_hitter!=1 or not p.requests or len(p.requests)<2 or
                    p.reception!=a.contacts or p.stroke is not None or a.velocity[1]<=.20):
                return
            req=p.requests[-1]
            if req["reception"]!=p.reception:
                return
            # Use only the current physical flight and carriage state for the
            # opponent. The first recorded feed is never an eligible reception.
            t=float(a.data.time);y=float(a.ball[1])
            key=(id(p),a.launches,p.reception)
            s=attempts.get(key)
            if s is None:
                s=Preparation();attempts[key]=s
            if -1.16<y<.16 and not a._received_bounce and t-s.last>=PREP_RATE_S:
                s.last=t
                path=p.flight.path(a.ball,a.velocity,a.spin,-1,bounced=False,horizon=FORECAST_HORIZON)
                result=short_goal(path,a.table_half_width)
                if result is not None:
                    s.goal,target=result
                    s.updates+=1
                    if not s.reported:
                        s.reported=True
                        audit.append(dict(mode="footwork_start",time=t,leg=len(p.requests)-1,
                                          request=req["target"],position=a.data.qpos[p.qpos:p.qpos+3].tolist(),
                                          measured_ball=a.ball.tolist(),forecast_apex=target.tolist(),
                                          staging=s.goal.tolist()))
            # The high clearance guard remains in effect even when the forecast
            # fibs. Only the existing native stroke planner can lower the blade.
            if s.goal is None:
                return
            if net_was and not p.pending_net and -.09<y<.16 and not s.tried_net:
                s.tried_net=True
                attained_plan(p,a,s,"actual net separation",audit)
            settled=(a._received_bounce and a._geom_ids["table"] not in a._previous_touches and
                     .04<y<.88)
            if settled and not s.tried_bounce:
                s.tried_bounce=True
                attained_plan(p,a,s,"actual legal bounce",audit)
            if p.stroke is None:
                q=a.data.qpos[p.qpos:p.qpos+7];dq=a.data.qvel[p.qvel:p.qvel+6]
                P._drive(a.data.xfrc_applied[p.body],q,dq,t,p.impact.dt,None,s.goal,p.home_quat)
        with patch.object(Native,"advance",move):
            yield
