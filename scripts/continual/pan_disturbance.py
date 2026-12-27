"""CL1673. One count of pan reference error after an earned arm return."""
from copy import deepcopy
from pathlib import Path
import gzip
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from . import inertial_release_native as native, inertial_release_extend as extension
from .inertial_release_native import policy, cpu, scoring, forks
from .inertial_release_score import ROLES, read
from .tail_recovery import COUNT

ROOT = Path('artifacts/cl1673_pan_disturbance')
LOCK = 'c721b147671119ff754e5d869b280453648d794738ea0a7926118bd3478fcec7'
MANIFEST = '396ac4afeb6a2faa13f317c36637f6691a912e9d281c6ff691fddf921039f1ea'
CASES = (21,20,7)
SIGNS = (1,-1)
OUT = ROOT/'games.json.gz'


class Disturbance:
    """External paired error. The selected policy still runs on every public read."""
    def __init__(self, agent, role, memory, sign):
        if sign not in SIGNS or role not in ROLES:
            raise ValueError((sign,role))
        self.agent = agent
        self.requests = agent.requests
        self.policy = agent if role=='original' else policy.Player(agent,memory[role])
        self.log = [] if role=='original' else self.policy.log
        self.receipts = 0
        self.at = None
        self.error = sign*COUNT/agent.player.bank.limits[0,0]

    def point(self):
        self.policy.point()

    def step(self, receipt, x, q, ref):
        t = self.agent.phase
        cmd = self.policy.step(receipt,x,q,ref)
        if receipt:
            self.receipts += 1
            if self.receipts==2:
                self.at = t
        if self.at is not None and t-self.at in (0,1):
            assert abs(cmd[0])<1.e-12 or (t!=self.at and abs(cmd[0]+self.error)<1.e-12)
            cmd = cmd.copy()
            cmd[0] = self.error if t==self.at else -self.error
            step,lo,hi = self.agent.player.bank.limits[:,0]
            assert abs(cmd[0])<=.8 and lo<=ref[0]+cmd[0]*step<=hi
        return cmd


def archives(files):
    manifest = policy.ROOT/'files.sha256'
    assert scoring.digest(manifest)==MANIFEST
    files.add(manifest)
    for line in manifest.read_text().splitlines():
        digest, path = line.split()
        assert scoring.digest(path)==digest
    games = read(native.SOURCE)['games']
    records = [read(policy.ROOT/(name+'.json.gz')) for name in ('trials','extension','completion')]
    rows = [r for d in records for r in d['rows']]
    assert len(rows)==48
    limits = np.array(records[0]['limits'])
    starts = {i:extension.restore(rows[:2*i],limits[0]) for i in CASES}
    prior = {(i,role):games[i] if j==0 else rows[2*i+j-1]
             for i in CASES for j,role in enumerate(ROLES)}
    return games, limits, starts, prior


def player(template, games, starts, i, role, sign):
    bank = template.player.acquired
    agent = deepcopy(template,memo={id(bank):bank})
    forks.restore(agent,games,i)
    return Disturbance(agent,role,deepcopy(starts[i]),sign)


def match(row, old, t):
    p = row['points'][0]
    ref = old['points'][0]
    assert t is not None and t==[j for j,o in enumerate(ref['obs']) if o[0]][1]
    assert p['obs'][:t+1]==ref['obs'][:t+1]
    assert p['actions'][:t]==ref['actions'][:t]
    np.testing.assert_allclose(p['obs'][t+2][3],ref['obs'][t+2][3],rtol=0,atol=1.e-12)


def run():
    protocol = ROOT/'PROTOCOL.md'
    assert scoring.digest(protocol)==LOCK
    if OUT.exists():
        raise FileExistsError(OUT)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study, stroke_replication_deck as roster
    from . import tail_recovery

    plan = env.S.C.NEAR.source.PLAN
    files = {Path(__file__), protocol, plan, native.SOURCE, roster.DECK, Path(tail_recovery.__file__)}
    games, limits, starts, prior = archives(files)
    deck = study.train.load(roster.DECK, files)['deck']
    ready = _read(plan)['ready']
    stock = study.game.game.cap.opening
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    rows = []
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        assert np.array_equal(limits, [v[:5] for v in res[2:]])
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        template = study.game.player(None,'carry')
        with patch.object(w.N,'S',far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for i in CASES:
                if cpu()>=380:
                    break
                for sign in SIGNS:
                    for role in ROLES:
                        if cpu()>=440:
                            return
                        active = player(template,games,starts,i,role,sign)
                        row = native.play(arena,res,env,roi,study,ready,feed,w,active,deck,i,games[i])
                        old = prior[i,role]
                        match(row,old,active.at)
                        row.update(changed=row['returns']!=old['returns'],role=role,sign=sign,at=active.at)
                        rows.append(row)
                        print(i,sign,role,old['returns'],row['returns'],round(cpu(),2),flush=True)
                        raw = json.dumps(dict(rows=rows,cpu=cpu(),pins=pins),separators=(',',':'),
                                         allow_nan=False).encode()
                        tmp = OUT.with_suffix('.tmp')
                        tmp.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0))
                        tmp.replace(OUT)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run()
