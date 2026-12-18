"""CL507. Separate starting-posture effects by differencing matched actions."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import late_axis as worker, motion_attention as attention, stroke_options as teacher
from . import recall_motor,reply_value

ROOT = Path('artifacts/cl507_stance_pairs')
ROLES = ('original','paired','single','shuffle','relative','nearest')
DATA = Path('artifacts/cl292_stroke_options/panel-0.json')


def integrate(start,actions,limits):
    stride,lo,hi = limits[:,:5]
    refs = [np.asarray(start)]
    for u in actions:
        refs.append(np.clip(refs[-1]+stride*u,lo,hi))
    return np.stack(refs)


def load(files):
    check = worker._read(DATA)
    assert all(worker.digest(k)==v for k,v in check['pins'].items())
    files.update([DATA,recall_motor.BANK,reply_value.ALLOCATION,Path(__file__)])
    files.update(Path(m.__file__) for m in (teacher,teacher.path,recall_motor,attention,recall_motor.prior))
    held = set(map(int,worker._read(reply_value.ALLOCATION)['deck']['fingerprints']))
    records = {}
    for i in range(2):
        p = Path(f'artifacts/cl261_range_control/trial-{i}.npz')
        files.add(p)
        with np.load(p) as z:
            for uid,j,m,u,f in zip(*(z[k] for k in ('launch','leg','mode','commands','forecast')),strict=True):
                if m==0:
                    records[uid,j] = u[0],f
    bank = recall_motor.Motor(False).params
    keys,values = [],[]
    for row in check['rows']:
        assert row['launch'] not in held
        f = np.asarray(row['forecast'])
        n = row['lead']+32
        states = row['states']
        def tape(s,k):
            return teacher.motion(bank,row['ids'][k],f,np.array(s['q']),n)
        u0,f0 = records[row['launch'],row['index'][2]]
        np.testing.assert_allclose(f0,f,rtol=0,atol=1.e-10)
        np.testing.assert_allclose(u0[:n],tape(states[0],states[0]['rank'][0]),rtol=0,atol=1.e-10)
        for k in states[0]['rank']:
            if all(all(s['award'][k]) for s in states):
                paths = []
                for s in states:
                    u = np.pad(tape(s,k),((0,46-n),(0,0)))
                    paths.append(integrate(s['q'][5:],u,bank['limits']))
                values.append(paths)
                keys.append(f)
                break
    return np.stack(keys),np.array(values),bank['limits']


def dependence(values,shuffle=False):
    other = values[:,1]
    if shuffle:
        other = other[np.random.default_rng(507).permutation(len(other))]
    d = values[:,0]-other
    x = d[:,:1]
    return (x*d).sum(0)/((x*x).sum(0)+1.e-8)


def weights(keys,q):
    d = (keys-q)/attention.SCALE[:6]
    cost = (d*d).sum(1)
    idx = np.argsort(cost,kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
    b = np.column_stack([np.ones(len(idx)),d[idx]])
    gram = b.T@(w[:,None]*b)+np.diag([0.]+[.08]*6)
    w *= b@np.linalg.solve(gram,np.eye(7)[0])
    return idx,w/w.sum()


def targets(memory,q,start):
    keys,values,_ = memory
    idx,w = weights(keys,q)
    t = np.minimum(46.,keys[idx,2,None]/q[2]*np.arange(1,47))
    j = np.floor(t).astype(int)
    def aligned(paths):
        row = np.arange(len(idx))[:,None]
        gap = (t-j)[:,:,None]
        return (1-gap)*paths[row,j]+gap*paths[row,np.minimum(j+1,46)]
    def mix(paths):
        return np.einsum('i,ijk->jk',w,aligned(paths))
    selection = values[idx]
    mean = selection.mean(axis=1)
    single = selection[:,0]
    def paired(shuffle):
        return mix(mean+dependence(values,shuffle)*(start-mean[:,:1]))
    return np.stack((paired(False),mix(single),paired(True),mix(single-single[:,:1])+start,aligned(single)[0]))


def step(target,ref,stride):
    return np.clip((target-ref)/stride,-.8,.8)


def generate(memory,q,start):
    stride,lo,hi = memory[2][:,:5]
    ref = start
    commands = []
    for desired in targets(memory,q,start).transpose(1,0,2):
        u = step(desired,ref,stride)
        ref = np.clip(ref+stride*u,lo,hi)
        commands.append(u)
    return np.stack(commands,axis=1)


def run(slot):
    files = set()
    memory = load(files)
    write = worker._write
    def choices(u,player,p,t,r):
        np.testing.assert_array_equal(memory[2],player.limits)
        start = np.array(p['obs'][t][3][:5])
        return np.concatenate((u[None],generate(memory,np.array(r['choice']['f']),start)))
    def save(path,data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path,data)
    with patch.object(worker,'_write',save):
        worker.run(slot,ROOT,choices)


if __name__=='__main__':
    run(int(sys.argv[1]))
