"""Opt-in compiled execution of the unchanged nominal body observer."""
import ctypes
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from inspect import getsource
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np

from .tt37_optical_clinic import OpticalClinic, NOMINAL_NO_LOAD

# Fixed before qualification; a changed observer must use its ordinary method.
REVIEWED = '9150f17f1fd0ae816c8ee37399931a1040ec3b40f142fd283cdbb7a81a58fa31'


@lru_cache(maxsize=1)
def kernel():
    root=TemporaryDirectory(prefix='tt167-body-')
    package=Path(mujoco.__file__).parent
    library=next(package.glob('libmujoco.so.*'))
    output=Path(root.name)/'body.so'
    command=['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',
             '-I',str(package/'include'),str(Path(__file__).with_suffix('.cpp')),
             str(library),f'-Wl,-rpath,{package}','-o',str(output)]
    try:
        subprocess.run(command,check=True,capture_output=True)
        function=ctypes.CDLL(str(output)).advance_body
    except BaseException:
        root.cleanup()
        raise
    p,i,d=ctypes.c_void_p,ctypes.c_int,ctypes.c_double
    function.argtypes=(p,p,p,p,p,i,i,p,p,p,p,p,d,d)
    function.restype=None
    return function,root


class BodyStep:
    def __init__(self, engine):
        if (mujoco.__version__!='3.17.0' or engine.body_model is None
                or engine.body_model.nplugin or engine.predict.micro!=8
                or hashlib.sha256(getsource(OpticalClinic.propagate).encode()).hexdigest()!=REVIEWED
                or getattr(engine.propagate,'__func__',None) is not OpticalClinic.propagate):
            raise ValueError('Unreviewed nominal body observer')
        self.engine=engine
        self.original=engine.propagate
        self.function=kernel()[0]
        self.positions=np.ascontiguousarray(engine.positions,dtype=np.intc)
        self.dofs=np.ascontiguousarray(engine.dofs,dtype=np.intc)
        self.motors=np.ascontiguousarray(engine.actuators,dtype=np.intc)
        self.calls=0

    def __call__(self,tick,q,reference):
        if (tick==0 or q.dtype!=np.float64 or reference.dtype!=np.float64
                or not q.flags.c_contiguous or not reference.flags.c_contiguous
                or q.shape!=self.positions.shape or reference.shape!=self.positions.shape
                or not np.isfinite(q).all() or not np.isfinite(reference).all()):
            return self.original(tick,q,reference)
        engine=self.engine
        self.function(engine.body_model._address,engine.body_state._address,
            self.positions.ctypes.data,self.dofs.ctypes.data,self.motors.ctypes.data,
            len(self.motors),engine.predict.micro,q.ctypes.data,reference.ctypes.data,
            engine.twin._joint_low.ctypes.data,engine.twin._joint_high.ctypes.data,
            engine.limits.ctypes.data,NOMINAL_NO_LOAD,engine.twin.control_dt)
        self.calls+=1


@contextmanager
def installed(engine, *, enabled=False):
    """Patch only the passed actor instance; disabled is an exact no-op."""
    if not enabled:
        yield None
        return
    runner=BodyStep(engine)
    with patch.object(engine,'propagate',runner):
        yield runner
