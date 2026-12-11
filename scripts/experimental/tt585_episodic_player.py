"""Frozen direct control with factual baseline-motion memory and public audit."""
from copy import copy,deepcopy
from time import process_time

import numpy as np

from . import tt585_episodic_memory as M


def clone_base(base):
    out=copy(base)
    out.__dict__.pop('command',None)
    # Banks, trees and learned preference matrices are read-only; these are
    # the actually changing public observer/phase/history fields.
    out.observed=deepcopy(base.observed);out.prior=deepcopy(base.prior)
    out.onsets=list(base.onsets);out.q_last=None if base.q_last is None else base.q_last.copy()
    return out


class Player(M.old.whole.Player):
    def __init__(self,role,memory):
        super().__init__('center',M._read(M.old.PLAN)['model'])
        self.role=role;self.memory=memory;self.decisions=[];self.public_rows=[];self.audit_cpu=0.
        self._dummy=None;self._twin=None;self._nominal=None
        self._original_base_command=self.base.command

    @property
    def cpu(self):return self.base.cpu+self.extra_cpu+self.audit_cpu

    def select(self,cut):
        selected,why=self.memory.decide(cut)
        feature=M.feature(cut)
        _,paid_node=self.memory.nearest(feature,1);_,failed_node=self.memory.nearest(feature,0)
        why.update(paid_node=paid_node,failed_node=failed_node)
        proposed=why['proposed']
        if self.role=='base':chosen=0
        elif self.role=='repair':chosen=proposed
        else:chosen=selected
        dummy=None
        if self._dummy is not None:
            fake=dict(cut,ref=np.zeros(len(cut['ref'])).tolist(),u=self._dummy.tolist())
            k,d=self.memory.decide(fake);dummy=dict(counterfactual_only=True,choice=k,evidence=d,
                nominal_u=self._dummy.tolist(),reference=[0.]*len(cut['ref']))
        self.decisions.append(dict(role=self.role,selected=chosen,evidence=why,zero_reference_dummy=dummy))
        return chosen,[float(k==chosen)for k in range(13)]

    def command(self,x,q,ref,stride,lo,hi):
        start=process_time();self._dummy=self._twin=None
        clock=self.clock.prior
        onset=(self.armed and x is not None and x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77 and clock.tick>=clock.next)
        if onset:
            twin=clone_base(self.base);dummy=clone_base(self.base)
            self._twin=twin.command(x,q,ref,stride,lo,hi)
            self._dummy=dummy.command(x,q,np.zeros_like(ref),stride,lo,hi)
        previous=q if self.past is None else self.past.copy();tick=self.tick;before=len(self.windows)
        self.audit_cpu+=process_time()-start
        # The real base uses true reference and the original method exactly
        # once. Its proposed command is captured without replacing that call.
        raw=self._original_base_command
        def capture(*args):
            u=raw(*args);self._nominal=u.copy();return u
        self.base.command=capture
        try:issued=super().command(x,q,ref,stride,lo,hi)
        finally:self.base.command=self._original_base_command
        start=process_time()
        if len(self.windows)>before:
            if self._twin is None:raise ValueError('Public onset prediction failed to preserve pre-command baseline history')
            error=float(max(abs(self._twin-self._nominal)))
            if error!=0.:raise ValueError(f'Same-history true-reference baseline clone differs:{error}')
            self.windows[-1].update(episodic=self.decisions[-1],true_reference_twin_error=error,
                real_reference=np.asarray(ref).tolist(),real_baseline_u=self._nominal.tolist())
        if self.role=='base'and not np.array_equal(issued,self._nominal):raise ValueError('Baseline audit changed a signed command')
        self.public_rows.append(dict(t=tick,x=None if x is None else np.asarray(x).tolist(),q=np.asarray(q).tolist(),
            ref=np.asarray(ref).tolist(),prev=np.asarray(previous).tolist(),base=self._nominal.tolist(),issued=issued.tolist()))
        self.audit_cpu+=process_time()-start
        return issued
