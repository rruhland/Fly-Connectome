"""Export exact intermediate state from an isolated, reviewed nominal rollout."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt120_native_continuation as tt
from .tt4_transfer_trial import _hash

STATE=mujoco.mjtState.mjSTATE_INTEGRATION

EXTRACT=r'''
extern "C" int tt145_copy_precontact_state(const PrefixPool* p,int k,double* dst,int n) {
    if (!p || k<0 || k>=static_cast<int>(p->rows.size())) return -1;
    const PrefixRow& row=p->rows[k];
    if (row.fault || row.struck || row.landed || static_cast<int>(row.state.size())!=n) return -1;
    std::copy(row.state.begin(),row.state.end(),dst);
    return row.bounced ? 1 : 0;
}
'''


@lru_cache(maxsize=1)
def lib():
    if _hash(tt.CPP)!=tt.REVIEWED:
        raise ValueError('Unreviewed local rollout source')
    package=Path(mujoco.__file__).parent
    native=next(package.glob('libmujoco.so.*'))
    work=TemporaryDirectory(prefix='tt145-export-')
    cpp,so=Path(work.name)/'exports.cpp',Path(work.name)/'exports.so'
    cpp.write_text(tt.source(tt.CPP.read_text())+EXTRACT)
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-fopenmp',
                    '-I',str(package/'include'),str(cpp),str(native),f'-Wl,-rpath,{package}',
                    '-o',str(so)],check=True)
    ext=ctypes.CDLL(str(so)); p=ctypes.c_void_p
    trial=ext.trial_strokes_v5
    trial.argtypes=(*tt.physics._native_trials()[0].argtypes,p,p,p)
    trial.restype=None
    make,free=ext.make_prefix_pool,ext.delete_prefix_pool
    make.argtypes,make.restype=(ctypes.c_int,),p
    free.argtypes,free.restype=(p,),None
    put=ext.tt145_copy_precontact_state
    put.argtypes,put.restype=(p,ctypes.c_int,p,ctypes.c_int),ctypes.c_int
    return trial,make,free,put,work


def safe(roll):
    a=roll.arena
    if a.launches or a.card is not None:
        raise ValueError('TT145 must never export a playing arena or true native point')
    if not tt.supported(roll):
        raise ValueError('TT145 handoff requires the reviewed same-physics kernel')


def pack(a):
    if a.launches or a.card is not None:
        raise ValueError('Forbidden true or playing arena state')
    b=np.empty(mujoco.mj_stateSize(a.model,STATE))
    mujoco.mj_getState(a.model,a.data,b,STATE)
    return b


def install(a,vector,bounced,tick):
    if a.launches or a.card is not None:
        raise ValueError('Never install a counterfactual into the playing arena')
    mujoco.mj_setState(a.model,a.data,vector,STATE)
    a._received_bounce=bool(bounced)
    a.steps=int(tick)
    mujoco.mj_forward(a.model,a.data)


def export(roll,goals,aim,cutoff,*,audit=False,traces=None):
    safe(roll)
    n=len(goals)
    native,make,free,copy,_=lib()
    pool=make(n)
    ids=np.arange(n,dtype=np.intc)
    feedback=np.zeros((n,9))
    def run(*args):
        native(*args,None,ids.ctypes.data,pool)
    try:
        if audit:
            f0=np.zeros_like(feedback)
            tr=None if traces is None else traces.copy()
            expect=(*roll.trajectories(goals,aim,cutoff,feedback=f0,traces=tr),f0,tr)
        with patch.object(roll,'trial',run):
            rate,scores=roll.trajectories(goals,aim,cutoff,feedback=feedback,traces=traces)
        if audit and not all(tt.exact(x,y) for x,y in zip(expect,(rate,scores,feedback,traces),strict=True)):
            raise ValueError('Nominal state-export changed a rate, predicted result or feedback bit')
        m=mujoco.mj_stateSize(roll.model,STATE)
        result=[]
        for i in range(n):
            out=np.empty(m)
            b=copy(pool,i,out.ctypes.data,m)
            result.append(None if b<0 else (out,bool(b)))
        return result,rate,scores,feedback
    finally:
        free(pool)
