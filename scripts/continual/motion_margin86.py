"""CL2086. Offline support for sustained energy in bounded periodic forcing."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import ctypes as ct
import gzip
import json
import math
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import minimum_filter1d

from .wrist_clock79 import SCALE, bodies
from .wrist_clock79_fit import recordings
from .field_drops import models

ROOT = Path("artifacts/cl2086_motion_margin")
CPP = Path(__file__).with_suffix(".cpp")
FIT = Path("artifacts/cl2019_receipt_court/motions.json.gz")
PINS = {
    ROOT / "PROTOCOL.md":"b13b2b7a02ea95ed0b15c80547cb6a9bc642052347e4f0561f2b099c6e592447",
    FIT:"2f763f64350643fa35663f8f2ddccc15eb4e358673a3bd09e1187eb0755a4644",
    Path("artifacts/cl2079_wrist_clock/bodies.json"):
        "f45937e00fed7b1986dde320d2f0de5a2ccbc72501f0af9b8aff5092c4fc75f5"}
# Maximum reference increment and change in increment (counts at 30 Hz).
LIMITS = {"practice":((8,)*3,(4,)*3), "brake":((8,)*3,(8,)*3),
          "archive":((10,10,9),(10,9,9)), "stress":((13,)*3,(13,)*3)}
HARMONICS = (-1/9, 0., 1/9)
BODIES = ("signed", "coupled")
GRAVITY = 9.81
PERIODS = range(24, 49)
RATE = 600


@lru_cache(maxsize=1)
def native():
    for file, expected in PINS.items():
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input {file}")
    with tempfile.TemporaryDirectory() as folder:
        out = str(Path(folder)/"forced.so")
        subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
                        str(CPP),"-o",out], check=True)
        lib = ct.CDLL(out)
    vec = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS","ALIGNED"))
    lib.margin86.argtypes = [vec,vec,ct.c_void_p,vec,ct.c_double,ct.c_int,ct.c_int,ct.c_int,vec]
    return lib


@lru_cache(maxsize=1)
def data():
    kernel = np.array(json.loads(gzip.decompress(FIT.read_bytes()))["kernels"]["same"])
    configs = models()[0]
    rigid = configs[0].copy()
    rigid[[130,135]] = 0.
    assert not configs[:,[107,110,111,112,113,114,131,132,136,137]].any()
    return kernel, bodies(), dict(zip(("rigid","A","B","C","D"), (rigid,*configs), strict=True))


def replay(u, arm, emit, tool="rigid", receipt=.00760):
    u = np.require(u, dtype=float, requirements="CA")
    if (u.ndim != 3 or u.shape[2] != 3 or not len(u) or not np.isfinite(u).all()
            or abs(u).max(initial=0.) > 34 or not 1 <= emit <= u.shape[1] or not 0 <= receipt <= 1/30):
        raise ValueError("Invalid diagnostic")
    k, laws, blades = data()
    assert k.shape == (3,3,11) and blades[tool].shape == (192,)
    ptr = None if arm == "signed" else laws[arm].ctypes.data
    result = np.empty((len(u), emit*20, 7))
    if native().margin86(blades[tool], k, ptr, u, receipt, len(u), u.shape[1], emit, result):
        raise ValueError("Unsupported response")
    return result


def metrics(reads, times):
    """Pooled pitch derivative RMS in degrees, using centered timestamps."""
    x = np.asarray(reads) * SCALE
    t = times
    out = []
    for _ in range(3):
        x = np.diff(x, axis=-2) / np.diff(t)[:, None]
        t = .5*(t[:-1]+t[1:])
        out.append(np.sqrt(np.mean(x*x, axis=(-2,-1))))
    return np.stack([*out, out[2]/np.maximum(1.e-9,out[0])], axis=-1)


def archive():
    trials = []
    for t in recordings(range(41,59)):
        # Exclude the initial jump into the first reference. Last selected
        # target has no subsequent measurement and is omitted in both series.
        u = t.u
        q = np.vstack([np.zeros(3),t.q])
        reference_t = t.ms[:-1]*.001 + t.rows[:,1]
        diff = np.diff(u,axis=0)
        trials.append(dict(id=t.key, command=metrics(u,reference_t).tolist(),
                           measured=metrics(q,t.ms*.001).tolist(), opening=u[0].tolist(),
                           peak_step=abs(diff).max(0).tolist(), peak_change=abs(np.diff(diff,axis=0)).max(0).tolist(),
                           reference_peak_deg_s=(abs(diff/np.diff(reference_t)[:,None]).max(0)*SCALE).tolist(),
                           measured_peak_deg_s=(abs(np.diff(q,axis=0)/np.diff(t.ms*.001)[:,None]).max(0)*SCALE).tolist(),
                           lo=u.min(0).tolist(), hi=u.max(0).tolist()))
    panel = {}
    for group, rows in {"R7":trials[:10], "R8":trials[10:], "all":trials}.items():
        def column(k):
            return np.asarray([r[k] for r in rows])
        panel[group] = dict(lo=column("lo").min(0).tolist(), hi=column("hi").max(0).tolist(),
                            **{k:column(k).max(0).tolist() for k in ("peak_step","peak_change",
                                "reference_peak_deg_s","measured_peak_deg_s")},
                            **{k:np.percentile(column(k),[50,95],axis=0).tolist()
                               for k in ("command","measured")})
    return dict(trials=trials, summary=panel)


def span(n):
    """n quarter-reads per oscillation, length of an integer repeated block."""
    return n//math.gcd(n,4)


def ease(x):
    x = np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def bank(n, name, centered):
    """Numerical probes, no ball or future observations. Time is in reads."""
    length = span(n)
    rate, acc = LIMITS[name]
    cycle = np.arange(-48, length)
    scale = ease((cycle+32)/32)
    nominal = ease((cycle+48)/16)
    shifts = np.array([0., .25, .5, .75])[:, None] + np.arange(-2,3)[None]*.5
    phase = (cycle[None, None, :] + shifts[:, :, None]) * (8.*np.pi/n)
    wave = np.sin(phase)[None] + np.asarray(HARMONICS)[:,None,None,None] * np.sin(3.*phase)[None]
    wave = wave/np.max(abs(wave[..., -length:]), axis=-1, keepdims=True)
    amplitude = np.arange(.5,34.1,.5)[:,None,None,None,None]
    scaled = amplitude * wave[None] * scale
    center = 0 if centered else np.minimum(0.,7.-amplitude)
    u = np.rint(scaled + center*nominal).astype(np.int16)
    du = np.diff(np.concatenate([u, u[..., -length:-length+2]], axis=-1), axis=-1)
    peak = abs(du).max(-1)
    turn = abs(np.diff(du, axis=-1)).max(-1)
    picks, signals = [], []
    for j in range(3):
        low = -34 if centered else (-25,-34,-34)[j]
        ok = (peak<=rate[j]) & (turn<=acc[j]) & (u.min(-1)>=low) & (u.max(-1)<=(34 if centered else 7))
        indices = len(ok)-1 - ok[::-1].argmax(0)
        if not ok.any(0).all():
            raise ValueError("No feasible amplitude")
        chosen = np.take_along_axis(u,indices[None,...,None],axis=0)[0]
        picks.append((indices+1)*.5)
        signals.append(chosen)
    rows = np.indices((3,4,5,5)).reshape(4,-1)
    shape, phase_id, shoulder, wrist = rows
    indices = (shoulder, 2*np.ones_like(wrist), wrist)
    ref = np.stack([signal[shape,phase_id,col] for signal,col in zip(signals,indices,strict=True)], axis=-1)
    amplitudes = np.stack([p[shape,phase_id,col] for p,col in zip(picks,indices,strict=True)], axis=-1)
    # Verify the boundary independently after assembling three axes.
    periodic = ref[:, -length:]
    cyc = np.tile(periodic,(1,2,1))
    d = np.diff(cyc,axis=1)
    valid = (abs(d)<=rate).all((1,2)) & (abs(np.diff(d,axis=1))<=acc).all((1,2))
    assert valid.all()
    copies = math.ceil(45/length)+1
    output = np.concatenate([ref[:,:-length], np.tile(periodic,(1,copies,1))],axis=1)
    return output[valid], rows.T[valid], amplitudes[valid]


def windows(y,n):
    # Slot i ends at candidate impact time i. Use (i-6, i+6] in 600 Hz units.
    lows = minimum_filter1d(y, size=12, axis=1, mode="wrap", origin=-1)
    return lows.reshape(len(y),-1,5*n).min(axis=1)


def cyclic_metrics(u):
    # Three additional prefix samples close all derivatives over the block.
    rolled = np.concatenate([u[:,-3:],u],axis=1)
    speed = np.diff(rolled,axis=1)
    v = np.sqrt(np.mean(speed[:,2:]**2,axis=(1,2))) * (SCALE*30)
    a = np.sqrt(np.mean(np.diff(speed,axis=1)[:,1:]**2,axis=(1,2))) * (SCALE*900)
    j = np.sqrt(np.mean(np.diff(speed,n=2,axis=1)**2,axis=(1,2))) * (SCALE*27000)
    return np.stack([v, a, j, j/np.maximum(1.e-9,v)],axis=1)


def analyze(trace,n,thresholds):
    v = trace[:,:,4]
    q = np.rint(trace[:,19::20,:3])
    motion = cyclic_metrics(q)
    speed = trace[:,:,6].max(1)
    angle = np.rad2deg(np.arccos(np.clip(trace[:,:,5],-1.,1.)))
    raw = windows(v,n)
    level = windows(np.where(angle<=3.,v,-1.),n)
    fast = speed <= 35. + 1.e-8
    smooth = (motion[:,2:]<=thresholds).all(1) & fast
    return dict(raw=raw, level=level, fast=fast, smooth=smooth, motion=motion, speed=speed,
                max_angle=angle.max(1))


def screens(pair):
    raw = np.stack([p["raw"] for p in pair])
    level = np.stack([p["level"] for p in pair])
    rate = np.logical_and.reduce([p["fast"] for p in pair])
    smooth = np.logical_and.reduce([p["smooth"] for p in pair])
    velocity = level.max(2).min(0)
    return dict(signed=raw[0].max(1), coupled=raw[1].max(1), unconstrained=raw.max(2).min(0),
                rate=np.where(rate,velocity,-1.), smooth=np.where(smooth,velocity,-1.),
                shared=np.where(smooth,level.min(0).max(1),-1.))


def horizon(n, corrected=True):
    return math.lcm(span(n), 3) if corrected else span(n)


def complete(u,n,corrected=True):
    extra = horizon(n, corrected) - span(n)
    if extra == 0:
        return u
    return np.concatenate([u,np.tile(u[:, -span(n):],(1,extra//span(n),1))],axis=1)
