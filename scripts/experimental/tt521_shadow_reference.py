"""Read the nominal reference one actually accumulates before tilt composition.

Real camera and encoders always enter the base field. Only the reference key
uses a separate, causal accumulator during this receive. Actuator commands
and all slew/joint limits use the real actual reference.
"""
from time import process_time

import numpy as np

from . import tt511_departure_action as action

ORIGINAL_CLONE=action.clone


class Player(action.Player):
    def configure(self,family,amount):
        super().configure(family,amount)
        self.nominal_reference=None

    def command(self,x,q,ref,stride,lo,hi):
        clock=process_time()
        nominal=getattr(self,'nominal_reference',None)
        running=self.enabled and not self.finished
        outward=running and x is not None and x[4]>.7
        if outward:self.finished=True;running=False
        handoff=nominal is not None and not running
        gap=np.zeros_like(ref)if nominal is None else np.asarray(ref)-nominal
        if running:
            if nominal is None:nominal=np.asarray(ref).copy()
            read_ref=nominal.copy()
        else:
            # Synchronize internal reference only. Never assign the live
            # servo reference, joints or plant state.
            read_ref=np.asarray(ref).copy();nominal=None
        raw=self.observed.base(x,q)
        key=self.observed.key(x,q,read_ref,raw)
        target,age,_=self.prior.observe(x,q,raw)
        if age>=0:
            self.tree,self.keys,self.targets=self.heads[age]
            target[:5]+=self.adjustment(key)
        self.last_target=target.copy()
        nominal_u=np.clip((np.clip(target,lo,hi)-read_ref)/stride,-.8,.8)
        untilted_actual_u=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        next_reference=np.clip(read_ref+stride*nominal_u,lo,hi)if running else None
        detail=None
        if running and x is not None and x[4]<-1. and x[1]<-.42:
            ramp=float(action.smooth((-x[1]-.42)/.48))if self.family=='tilt'else float(action.smooth((-x[1]-.85)/.75))
            target,detail=action.compose(target,x,ramp*self.amount,self.family,lo,hi)
        output=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        if running or handoff:
            detail=detail or dict(requested=0.,mapped_center_change=[0.,0.,0.],
                mapped_normal_angle_rad=0.,requested_joint_delta=[0.]*5)
            self.moves.append(dict(t=self.calls,**detail,nominal_u=untilted_actual_u.tolist(),
                actually_issued_delta=(output-untilted_actual_u).tolist(),
                reference_read=read_ref.tolist(),actual_reference=np.asarray(ref).tolist(),
                nominal_accumulator_command=nominal_u.tolist(),
                nominal_reference_next=None if next_reference is None else next_reference.tolist(),
                handoff_to_actual_reference=bool(handoff),handoff_reference_gap=gap.tolist(),
                handoff_reason=('observed_outward'if outward else 'external_disable')if handoff else None))
        self.nominal_reference=next_reference
        self.calls+=1;self.cpu+=process_time()-clock
        return output


def clone(player):
    out=ORIGINAL_CLONE(player)
    out.__class__=Player
    out.nominal_reference=None
    return out
