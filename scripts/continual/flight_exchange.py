"""CL1557. Archive and independently reissue complete experimental motions."""
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import flight_switch as active, sliding_impact as fork, motion_alternative as body
from . import paired_lift_prefix as store, contact_budget as contact
from .flight_switch import job, PANELS, law
from .sliding_impact import sim

ROOT = Path('artifacts/cl1557_flight_exchange')
PLAYERS = ('plus','zero')


def capture(g, panel, player):
    """Keep entire physical prehistory, including inactive windows, through one free-fall read."""
    path = active.path(g,panel,player)
    rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
    check, constants = subprocess.check_output, sim.constants()
    output = []
    ec = sim.base

    def dispatch(args,**kw):
        if args==['node',ec.SCRIPT]:
            args = ['node','-r','./scripts/continual/fast_impact.cjs',ec.SCRIPT]
        return check(args,**kw)

    def prefix(r,_):
        a = [v['issued'] for v in r['trace']]
        t = r['warm']+r['idle']+r['prefix']['prep']
        assert not r['trace'][16]['started']
        return dict(cuts=[dict(cut=16)],n=r),dict(commands=a,origin=r['prefix']['origin'],
            edits=[dict(cut=16,options=[a[16:17]])],before=[v['issued'] for v in t])

    def record(w,at,_,r):
        steps = r['trace'][16:]
        state = sim.reach.pack(w,r,steps[0],16)
        assert at==1 and not state['hits']
        p = np.r_[sim.parameters(r,state,constants,'online',g),w.spin,w.mu]
        u = np.asarray([t['issued'] for t in steps])/sim.STEP
        assert np.array_equal(u,np.rint(u))
        motion = np.asarray([t['measured'] for t in steps])
        error = float(abs(body.measured(p,u)[:-1]-motion).max())
        assert error<1.e-8
        start = next((j for j,t in enumerate(steps) if t['started']),None)
        stop = next((j for j,t in enumerate(steps) if t['stopped']),len(steps))
        output.append(dict(seed=r['seed'], group=g, offer=r['offer'], history=panel, player=player,
            params=p.tolist(), start=start, stop=stop, tape=u.astype(int).tolist(),
            measured=error, expected=sim.values(r['contacts'])))

    with active.condition(g,panel,player,[],[]) as run:
        adapter = SimpleNamespace(setup=lambda _:nullcontext(),offers=lambda g:list(run.play.offers(g))[:-1])
        with (patch.multiple(ec,run=adapter,design=prefix,evaluate=record),
              patch.object(subprocess,'check_output',dispatch)):
            ec.build(g,rows,[None]*len(rows))
    assert len(output)==6
    return output


def evaluate(reissue, r):
    u = np.array(r['tape'])
    prefix = u.copy()
    if r['start'] is not None:
        prefix[r['start']:] = u[r['start']-1]
    else:
        assert np.all(u==u[0])
    deadline = (r['params'][107]+r['stop'])/30
    records = {}
    for name in law.LAWS:
        setting = law.calibration(name,.62,2.,0.)
        raw = reissue(r['params'],np.stack([u,prefix]),setting)
        if name==r['history']:
            expected = np.array(r['expected']).reshape(-1,5)
            actual = raw[0,raw[0,:,3]>0,:5]
            np.testing.assert_allclose(expected,actual,atol=1.e-7,rtol=0,err_msg=str(r['seed']))
            r['error'] = float(abs(actual-expected).max(initial=0.))
        valid = (raw[:,:,3]>0)&(raw[:,:,3]<deadline)
        powers = contact.counts(raw[None],deadline)[0]
        if r['start'] is None:
            assert np.array_equal(raw[0],raw[1]) and not powers.any()
        records[name] = dict(hits=powers.tolist(),ordinary=valid.sum(1).tolist(),
            impacts=raw[0,raw[0,:,3]>0].tolist(),stationary=raw[1,raw[1,:,3]>0].tolist())
    r.update(records=records,deadline=deadline)


def main(g):
    cost = active.ROOT/f'cost-{g}.json'
    files = [ROOT/'PROTOCOL.md',Path(__file__),cost,sim.FIT,sim.CPP,sim.CPP.with_suffix('.cjs'),
             sim.base.SCRIPT, fork.CONTACT,*(Path(x.__file__) for x in
             (fork,active,body,store,contact,job,law,sim,sim.reach,sim.base))]
    checks = json.loads(cost.read_bytes())['pins']
    for p,h in checks.items():
        assert job.base.digest(p)==h
        files.append(Path(p))
    rows = []
    with law.runtime(fork) as reissue:
        for panel in PANELS:
            for player in PLAYERS:
                cases = capture(g,panel,player)
                for r in cases:
                    evaluate(reissue,r)
                rows.extend(cases)
                print(g,panel,player,len(rows),job.base.cpu(),flush=True)
    result = dict(cpu=job.base.cpu(),pins=store.pins(files),rows=rows)
    with (ROOT/f'part-{g}.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main(int(sys.argv[1]))
