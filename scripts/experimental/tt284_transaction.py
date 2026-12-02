"""Fork only the public-state near planner before a speculative stock search."""
from copy import copy, deepcopy
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from .tt120_native_continuation import ContinuePlayer, ContinueRollout


# Stock search rewrites these choice and ranking fields. Also fork the temporal
# context and bookkeeping so speculative consumption can never leak on rejection.
PYTHON = ('best','tick','lease','next','rng','diag','notes','metrics','in_rank',
          'decision_tick','reranks','samples','serial','open','calls','prefix')
STATIC = {'coverage','raw','variant','budget','reuse','reviewed','audit_prefix','motor'}
NESTED = {'priors','engine','geometry','continuation'}
TRACKED = {'previous','rate','reference','latest','tracker','tick','bounced'}


def duplicate_data(model):
    return mujoco.MjData(model)


class Fork:
    """Use private nominal solver data, geometry scratch and continuation memory."""
    def __init__(self, player, alternate):
        if type(player) is not ContinuePlayer:
            raise ValueError('Fork ownership is reviewed only for the intact continuation controller')
        self.alternate=alternate
        self.other=copy(player)
        src=player.engine
        dst=self.other.engine=copy(src)
        dst.twin=copy(src.twin)
        dst.twin.data=duplicate_data(src.twin.model)
        dst.body_state=duplicate_data(src.body_model)
        dst.predict=copy(src.predict)
        dst.predict.arena=dst.twin
        self.other.geometry=copy(player.geometry)
        self.other.geometry.data=duplicate_data(player.geometry.model)
        self.other.geometry.linear=player.geometry.linear.copy()
        self.other.geometry.angular=player.geometry.angular.copy()
        self.other.priors=copy(player.priors)
        self.other.priors.online=alternate
        self.other.continuation=ContinueRollout(dst.predict,audit=player.continuation.audit) if player.continuation else None

    def close(self):
        if self.other.continuation is not None:
            self.other.continuation.close()

    def sync_from(self, player):
        unexpected=set(vars(player))-(set(PYTHON)|STATIC|NESTED|{'search'})
        if unexpected:
            raise ValueError(f'Unreviewed mutable actor state: {sorted(unexpected)}')
        other=self.other
        if 'search' in vars(other):
            # Never call a patched method bound to the primary actor.
            del other.__dict__['search']
        for name in PYTHON:
            if hasattr(player,name):
                setattr(other,name,deepcopy(getattr(player,name)))
            else:
                other.__dict__.pop(name,None)
        other.motor=player.motor
        src,dst=player.engine,other.engine
        for name in TRACKED:
            value=getattr(src,name,None)
            setattr(dst,name,value.copy() if isinstance(value,np.ndarray) else value)
        # `tracker` and its immutable latest fit are public observations. Only
        # `rotation(now)`, a read-only formula, is called on that camera filter.
        mujoco.mj_copyData(dst.twin.data,src.twin.model,src.twin.data)
        mujoco.mj_copyData(dst.body_state,src.body_model,src.body_state)
        for name in ('steps','_received_bounce'):
            setattr(dst.twin,name,getattr(src.twin,name))
        mujoco.mj_copyData(other.geometry.data,player.geometry.model,player.geometry.data)
        other.geometry.linear[:]=player.geometry.linear
        other.geometry.angular[:]=player.geometry.angular
        if player.continuation is not None:
            for k in ('hits','saved','audited'):
                setattr(other.continuation,k,getattr(player.continuation,k))
            # `ContinueRollout.search()` cannot be called recursively and
            # clears all per-search lookup slots before use.
            if player.continuation.offset:
                raise ValueError('Cannot fork during a native continuation batch')

    def adopt(self, player):
        """Commit only after the alternate issues a stock-accepted scored plan."""
        alt=self.other
        for k in PYTHON:
            if hasattr(alt,k):
                setattr(player,k,getattr(alt,k))
        src,dst=alt.engine,player.engine
        dst.bounced=src.bounced
        for k in ('steps','_received_bounce'):
            setattr(dst.twin,k,getattr(src.twin,k))
        mujoco.mj_copyData(dst.twin.data,src.twin.model,src.twin.data)
        mujoco.mj_copyData(player.geometry.data,alt.geometry.model,alt.geometry.data)
        player.geometry.linear[:]=alt.geometry.linear
        player.geometry.angular[:]=alt.geometry.angular
        if player.continuation is not None:
            for k in ('hits','saved','audited'):
                setattr(player.continuation,k,getattr(alt.continuation,k))

    def search(self, *args, cpu_limit, candidates):
        start=process_time()
        other=self.other
        trial=other.trial
        count=0

        def guarded(goals, **kw):
            nonlocal count
            if count+len(goals)>candidates or process_time()-start>cpu_limit:
                raise BudgetStop()
            count+=len(goals)
            return trial(goals,**kw)

        try:
            with patch.object(other,'trial',guarded):
                other.search(*args)
            stop=process_time()-start>cpu_limit
        except BudgetStop:
            stop=True
        return stop,count,process_time()-start


class BudgetStop(Exception):
    pass
