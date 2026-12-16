"""CL382. Distinct learned examples adjusted to one requested outcome."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import swing_room as center
from .swing_room import job,actor,forecast,digest,_read,_write

ROOT = Path('artifacts/cl382_motor_neighborhood')
ROLES = ('center','second','third','fourth','fifth','median','representative')


def order(bank,f,initial):
    e,dv,t = actor.table.motor.path.differences(bank,f)
    dt = t-bank['t']
    raw = np.sum(((f[[0,1,3,4,5]]-bank['forecast'][:,[0,1,3,4,5]])/[.08,.065,1.,.95,1.])**2,axis=1)
    pose = np.einsum('ij,ijk,ik->i',e,bank['metric'],e)
    cost = .25*raw+.65*pose+.30*np.sum(dv**2,axis=1)
    rate = np.max(abs(bank['goal']-initial[:5]),axis=1)/np.maximum(.05,t)
    cost += 3.*np.maximum(0.,rate-2.6)**2+.05*(dt/.05)**2
    cost += .6*(~bank['stable'])
    cost[~bank['won']|(bank['source']>=103)] = np.inf
    ids = []
    for _ in range(5):
        j = int(np.argmin(cost))
        assert np.isfinite(cost[j])
        ids.append(j)
        cost[bank['source']==bank['source'][j]] = np.inf
    return ids


def requests(player,arm,shift,h,r):
    f,d = actor.table.forecast(player,h)
    theta = np.asarray(r['estimate'])
    adjusted = f+d@theta
    bank = player.params
    ids = order(bank,adjusted,h['q'])
    rows = []
    for j in ids:
        # Reuse the exact contact readout for a specific recalled example.
        selected = dict(bank,won=np.arange(len(bank['won']))==j)
        with patch.object(player,'params',selected):
            q,v,t = actor.request(player,arm,h,f,adjusted,theta,'empirical',r['sign'])
        dx = center.change(arm,shift,adjusted,q,v,t,player.limits,r['sign'])[-1]
        rows.append((q+dx[:5],v,t+dx[5]))
    return ids,rows


def representative(rows):
    values = np.stack([np.r_[q/.15,v/.015,t/2.] for q,v,t in rows])
    return int(np.argmin(np.sum(abs(values-np.median(values,axis=0)),axis=1)))


def commands(player,h,goals):
    ids,rows = goals
    u = np.stack([actor.movement(player,q,v,t,h['ref']) for q,v,t in rows])
    return np.stack([*u,np.median(u,axis=0),u[representative(rows)]])


def run(slot):
    baseline = center.ROOT/f'case-{slot}.json.gz'
    expected = iter(_read(baseline)['rows'])
    def check(p,j,v):
        r = next(expected)
        assert (p['card']['id'],j)==(r['id'],r['leg'])
        assert v==r['outcomes'][-1]
    def save(path,d):
        assert next(expected,None) is None
        d['pins'][str(baseline)] = digest(baseline)
        for f in (Path(__file__),Path(job.__file__),Path(center.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,requests=requests,commands=commands,check=check,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
