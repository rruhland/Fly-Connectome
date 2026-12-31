"""CL2027. Offline capacity test for directional pitch motion at a vertical repeat."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import arrival_skill_alternative as earlier
from . import field_drops as drops

CPP = Path(__file__).with_suffix(".cpp")
ROOT = Path("artifacts/cl2027_cycle_margin")
BODIES = ("pool","signed","delay","lead")
VARIANTS = ("desk","faster","symmetric","rigid")
PERIODS = tuple(range(6,13))


@lru_cache(maxsize=1)
def library():
    with TemporaryDirectory() as folder:
        dll = Path(folder)/"margin.so"
        subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-fPIC","-shared",
                        str(CPP),"-o",str(dll)],check=True)
        lib = ct.CDLL(str(dll))
    vector = np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    integers = np.ctypeslib.ndpointer(dtype=np.int32,flags=("C_CONTIGUOUS","ALIGNED"))
    lib.maximize.argtypes = [ct.c_int,ct.c_int,vector,vector,integers]
    lib.maximize.restype = ct.c_int
    return lib


def maximize(costs):
    costs = np.require(costs,dtype=np.float64,requirements=["C","A"])
    if (costs.ndim!=3 or not len(costs) or costs.shape[2]!=17
            or not 2<=costs.shape[1]<=12 or not np.isfinite(costs).all()):
        raise ValueError("Expected complete rate payoffs")
    count,n,_ = costs.shape
    out = np.empty(count)
    rates = np.empty((count,n),dtype=np.int32)
    if library().maximize(n,count,costs,out,rates)<=0:
        raise ArithmeticError("No final rate state")
    assert not rates.sum(axis=1).any() and np.max(abs(rates))<=8
    assert np.max(abs(rates-np.roll(rates,1,axis=1)))<=4
    np.testing.assert_allclose(out,costs[np.arange(count)[:,None],np.arange(n),rates+8].sum(axis=1),
                               rtol=1.e-12,atol=1.e-12)
    return out,rates


def setup(tool,body,variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    tools,fits = drops.models()
    p = tools[tool].copy()
    fit = fits[body]
    gain = p[31:58].reshape(3,9)[:,-1]
    response = fit/fit[0,:,8,None]*gain[:,None]
    if variant=="faster":
        for row in response.reshape(-1,9):
            row[:] = np.interp(np.arange(9)*1.25,np.arange(9),row)
    if variant=="symmetric":
        response[1:] = response[:1]
    if variant=="rigid":
        p[[130,135]] = 0.
    p[106] = 0.
    return drops.c.stationary(drops.c.config(p,responses=response),(0.,0.,.22),tilt=0.)


def velocity(gains,n):
    """Signed step increments -> measured velocities at the native time samples."""
    h = np.diff(gains,prepend=0.)
    z = sum(v*np.roll(np.eye(n),k,axis=0) for k,v in enumerate(h))
    q = np.where(earlier.END[None,:,None]<=.96,np.roll(z,1,axis=0)[:,None],z[:,None])
    return 30.*q.reshape(-1,n)


def mapping(p,n):
    """F times rates plus G times positive rates, including periodic bending."""
    gain = p[31:58].reshape(3,9)
    plus = np.pad(p[144:168].reshape(3,8),((0,0),(0,1)))
    blocks = [w*velocity(h,n) for law in (gain,plus)
              for w,h in zip(earlier.levers(p),law,strict=True)]
    rigid = np.column_stack(blocks)
    full = rigid+sum(earlier.flex(rigid,v) for v in p[128:138].reshape(2,5))
    return full.reshape(n*22,2,3,n)


def solve(matrix):
    """Batch maximize instantaneous speed or a weighted sum for one periodic arm."""
    count,_,axes,n = matrix.shape
    u = np.arange(-8,9)
    table = matrix[:,0,:,:,None]*u+matrix[:,1,:,:,None]*np.maximum(0,u)
    values,rates = maximize(table.reshape(count*axes,n,17))
    return values.reshape(count,axes).sum(axis=1),rates.reshape(count,axes,n).transpose(0,2,1)


def command(rates):
    out = np.cumsum(rates,axis=-2)
    out -= np.rint((out.min(axis=-2)+out.max(axis=-2))/2.).astype(int)[...,None,:]
    assert np.max(abs(out))<=34
    return out


def motions(matrix,rates):
    return (np.einsum("tan,bna->bt",matrix[:,0],rates)
            +np.einsum("tan,bna->bt",matrix[:,1],np.maximum(0,rates)))


def screen(p,n):
    matrix = mapping(p,n)
    t = (np.arange(n)[:,None]+earlier.END).ravel()
    window = abs((t[None]-earlier.END[:,None]+n/2.)%n-n/2.)<=.30+1.e-9
    average = np.einsum("pt,tian->pian",window/window.sum(axis=1,keepdims=True),matrix)
    upper,rates = solve(np.concatenate((matrix[:22],average)))
    speed = motions(matrix,rates)
    lower = np.where(window[None],speed[:,None],np.inf).min(axis=2)
    best,phase = np.unravel_index(lower.argmax(),lower.shape)
    point = int(upper[:22].argmax())
    np.testing.assert_allclose(np.diag(speed[:22,:22]),upper[:22],atol=1.e-11)
    assert lower.max()<=upper[22:].max()+1.e-10
    return dict(point=upper[point],phase=point,rates=rates[point],point_by_phase=upper[:22],
                robust_hi=upper[22:].max(),upper_by_phase=upper[22:],robust_lo=lower[best,phase],
                window_phase=int(phase),window_rates=rates[best])
