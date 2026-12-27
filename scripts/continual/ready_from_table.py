"""CL1704. An empirical joint-response prior learned from table motion."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import transfer_impulses as previous, paired_spin_drive_screen as screen
from .transfer_impulses import table, lift, run, fit, motion, films, src, ref

ROOT = Path('artifacts/cl1704_ready_from_table')
MODES = ('prior','ready','pooled','reverse','generic','fixed','reset')
ARMS = table.NOVEL


def practice(files):
    archive = table.table.DONOR
    files.extend([archive,lift.cycle.PREFIX])
    base = np.array(json.loads(lift.cycle.PREFIX.read_bytes())['rows'][0]['params'])
    segments = [r for g in table.table.requests(archive)[0] for r in g]
    rng = np.random.default_rng(170400)
    examples = []
    for j in range(256):
        p = base.copy()
        omega = rng.uniform(.55,2.3,(3,1))
        damping = rng.uniform(.50,.94,(3,1))
        delay = rng.uniform(0,1.8,(3,1))
        gain = rng.uniform(.70,1.10,(3,1))
        t = omega*np.maximum(0.,np.arange(1,10)-delay)
        k = np.sqrt(1-damping*damping)
        y = 1-np.exp(-damping*t)*(np.cos(k*t)+damping*np.sin(k*t)/k)
        p[31:58] = (gain*y).ravel()
        p[106] = rng.choice([-1.,0.,1.])
        requests = [segments[i] for i in rng.choice(len(segments),5,replace=False)]
        # Parameters enter only the simulated command reissue.
        records = table.study.table_receipts(p,requests)
        examples.append(previous.learn(run.start(1)[0],records)[:24].reshape(3,8))
    a = np.stack(examples)
    return a.mean(0),np.stack([np.cov(x.T) for x in a.transpose(1,0,2)])


def evidence(p,z,original):
    # Evaluator reconstruction of the Ready observations for the selected body.
    prep = z['prefix']['prep']
    u = np.array([t['issued'] for t in [z['idle'][-1],*prep]])/run.STEP
    arm = p.copy()
    arm[110:115] = u[0]
    q = run.audit.archive.measured(arm,u[1:])[:,1:4]
    q = np.floor(q/run.STEP+.5)
    if original:
        recorded = np.array([t['encoder'][1:4] for t in prep]+[z['trace'][0]['encoder']])/run.STEP
        np.testing.assert_array_equal(q,recorded)
    assert abs(np.diff(u,axis=0)).max()<=2 and abs(u).max()<=34
    np.testing.assert_array_equal(u[-1],p[110:115])
    return u[:,1:4],q


def condition(u,q,mean,cov):
    """Condition each impulse response on measured displacements from rest."""
    result = mean.copy()
    for k in range(3):
        changed = np.flatnonzero(np.diff(u[:,k]))
        if len(changed)==0:
            continue
        x = np.lib.stride_tricks.sliding_window_view(np.pad(u[:,k]-u[0,k],(7,0)),8)[:,::-1]
        # One observation per read through a single full response to the last write.
        interval = slice(changed[0]+1,changed[-1]+10)
        xx = x[interval]
        y = q[interval,k]-q[0,k]
        gain = cov[k]@xx.T
        result[k] += gain@np.linalg.solve(np.eye(len(xx))+xx@gain,y-xx@mean[k])
    return result


def initial(u,q,prior):
    mean,cov = prior
    bank = run.start(len(MODES))
    ready = condition(u,q,mean,cov)
    bank[1,:24] = ready.ravel()
    bank[2,:24] = mean.ravel()
    bank[3,:24] = ready[[1,0,2]].ravel()
    w = bank[0,:24].reshape(3,8)
    raw = bank[0,24:].reshape(24,24)
    blocks = np.stack([raw[i:i+8,i:i+8] for i in (0,8,16)])
    scale = np.trace(cov,axis1=1,axis2=2)/np.trace(blocks,axis1=1,axis2=2)
    bank[4,:24] = condition(u,q,w,blocks*scale[:,None,None]).ravel()
    bank[5:] = bank[1]
    return bank


def block(name,h,z,arm,prior,play,sim,games):
    def body(e):
        return e['p'][0] if arm=='ordinary' else table.condition(e,arm,None)
    p = body(h[0])
    g = h[0]['r']['group']
    assert h[0]['r']['seed']==z['seed']
    u,q = evidence(p,z,arm=='ordinary')
    first = initial(u,q,prior)
    bank = first.copy()
    challenge = table.study.table_receipts(p,games[2*g+1])
    before = previous.predict(bank,challenge)
    rows = []
    for e in h:
        r = e['r']
        p = body(e)
        bank[6] = first[6]
        x = np.repeat(fit.baseline(e)[None],len(bank),axis=0)
        issued,pos = play(p,e,x,bank)
        issued[5:6],pos[5:6] = play(p,e,x[5:6],first[5:6].copy(),learning='fixed')
        bank[5] = first[5]
        fit.motor.check_commands(e,issued)
        if arm=='ordinary':
            np.testing.assert_array_equal(issued[0],e['tape'])
        if r['offer']==0:
            np.testing.assert_array_equal(issued[1],issued[6])
        def grade(t):
            return sim(fit.timing.desynchronize(p,t),issued,e['setup'])
        y = grade(0)
        if arm=='ordinary':
            np.testing.assert_allclose(y[0,y[0,:,3]>0,:5],np.array(r['expected']).reshape(-1,5),atol=1.e-7,rtol=0)
        n,high = [run.fit.prev.count(y,e['deadline'],mm) for mm in (45,50)]
        floor = np.minimum(n,np.minimum(*[run.fit.prev.count(grade(t),e['deadline']) for t in (-6,6)]))
        a,b,c = motion.motion(e,pos,issued)[1:] if e['frames'] else [np.zeros(len(n))]*3
        rows.append(dict(seed=r['seed'],level=p[109],group=g,offer=r['offer'],hits=n.tolist(),high=high.tolist(),
                    floor=floor.tolist(),turns=a.tolist(),issued=b.tolist(),tail=c.tolist(),
                    second=y[:,1,:5].tolist(),third=y[:,2,:5].tolist(),changed=(issued!=issued[:1]).any((1,2)).tolist(),
                    pitch=issued[:,:,1:4].astype(int).tolist()))
    return dict(panel=name,arm=arm,group=g,commands=u.tolist(),observations=q.tolist(),initial=first[:,:24].tolist(),
                before=before,after=previous.predict(bank,challenge),rows=rows)


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',fit.FIT,table.table.TEST,*run.sources(),
            *(Path(m.__file__) for m in (previous,screen,fit,fit.timing,fit.motor,motion,films,table,table.study,
             table.table,table.table.windows,table.table.motor,table.phase,run.audit.archive))]
    prior = practice(files)
    games = table.table.requests(table.table.TEST)[0]
    data = {'standard':[],'changed':[]}
    with fit.runtime() as (play,sim):
        for k in ('shared','replica','recent'):
            current = k=='recent'
            histories = films.histories(files) if current else films.film.histories(files,k)
            for g,h in enumerate(histories):
                path = films.sim.path(g,'erase') if current else films.film.PANELS[k].ROOT/f'tree-{g}.json.gz'
                files.append(path)
                r = json.loads(gzip.decompress(path.read_bytes()))[0]
                data['standard'].append(block(k,h,r,'ordinary',prior,play,sim,games))
                if current:
                    for arm in ARMS:
                        data['changed'].append(block(k,h,r,arm,prior,play,sim,games))
            print(k,ref.job.cpu(),flush=True)
    stats = {k:screen.report(k,[r for b in blocks for r in b['rows']],MODES) for k,blocks in data.items()}
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(data=data,stats=stats,modes=MODES,mean=prior[0].tolist(),
                      covariance=prior[1].tolist(),pins=src.pins(files),cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
