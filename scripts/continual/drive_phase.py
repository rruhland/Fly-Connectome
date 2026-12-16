"""CL375. Diagnostic only. Manipulate reference timing and requested contact speed."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import recovery_teacher as old,flight_goals
from .recovery_teacher import paths,digest,_read,_write

ROOT = Path('artifacts/cl375_drive_phase')
ROLES = ('early','speed','phase','both')
replay = old.branch
standard = old.command


def follow(q,v,remaining,ref,limits):
    stride,lo,hi = limits
    target = q+np.clip(1.-remaining,-3.,3.)*v
    u = np.clip((target-ref)/stride,-.8,.8)
    return u,np.clip(ref+stride*u,lo,hi)


def motion(r,role):
    f = r['fits']['free']
    point,vin = paths.fits.static.warning.at_clock(np.array(r['y']),f['clock'])
    vout = flight_goals.goal(point,f['side'],'gravity')
    axis = (vout-vin)/np.linalg.norm(vout-vin)
    def velocity(gain):
        return float((vout+(gain-1)*vin)@axis/gain)
    np.testing.assert_allclose(velocity(1.935),f['need'],atol=1.e-9)
    need = velocity(1.8) if role in ('speed','both') else f['need']
    return dict(r,fits=dict(free=dict(f,need=need)))


def clean(u):
    return bool(u['same'] and not u['blocked'] and u['paid'])


def branch(a,w,guard,limits,p,r,early,role):
    modified = motion(r,role)
    command = follow if role in ('phase','both') else standard
    with patch.object(old,'command',command):
        def run(dz):
            t = 0
            exchange = a.exchange
            at = int(round(modified['fits']['free']['clock']+r['cue']))-6
            def step(*args):
                nonlocal t
                if t==at and dz:
                    assert old.event(a.events,'legal_return',-1,r['leg'])
                    a.data.qpos[a._ball_joint+2] += dz
                t += 1
                return exchange(*args)
            with patch.object(a,'exchange',step):
                u = replay(a,w,guard,limits,p,modified,early,'early')
            assert not dz or t>at
            return u
        base = run(0.)
        stress = [run(dz) for dz in (-.001,.001)] if clean(base) else []
        return dict(**base,stress=stress,need=modified['fits']['free']['need'])


def run(index):
    def save(path,d):
        for f in map(Path,[__file__,flight_goals.__file__,paths.fits.__file__,paths.fits.static.warning.__file__]):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(old,ROOT=ROOT,ROLES=ROLES,branch=branch,_write=save):
        old.run(index)


if __name__=='__main__':
    run(int(sys.argv[1]))
