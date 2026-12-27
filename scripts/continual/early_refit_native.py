"""CL1696. Verify the original prefixes and compare offline native outcomes."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import early_refit as model, late_meeting_drive as drive
from .early_refit import ROOT, OLD
from .late_meeting_capture import cpu, digest, pins

ARCHIVE = model.pace.ROOT/'trials.json.gz'
HASH = 'a61341c71c3e5d907029d01b38ed94b375276fea48d3d5ec764a7df7262c3a2f'


def grade(job, env, t, cut, batch, prev):
    # Unchanged ordinary controls use the pinned grades from CL1609 off warnings.
    wide = len(batch)>4
    keys = list(range(len(batch))) if wide else [3]
    out, q, steps = drive.proof(job, env, cut, batch[keys])
    nominal = out['legal'].astype(bool)
    hit = (out['approach'][:,18]==1).tolist()
    stable = nominal.copy()
    checks = []
    ids = np.flatnonzero(nominal)
    if len(ids):
        for index, dz in enumerate((-.001,.001), 1):
            state = t.A.shifted(env[2], cut, dz)
            shifted, _, _ = drive.proof(job, env, state, batch[keys][ids])
            moved = shifted['legal'].astype(bool)
            if wide:
                for i, ok in zip(ids, moved, strict=True):
                    if i<3:
                        assert ok==prev['wins'][index][OLD[i]]
            checks.append(moved.tolist())
            stable[ids] &= moved
    legal = nominal.tolist()
    stable = stable.tolist()
    old = np.array(prev['wins'])[:, OLD]
    if wide:
        assert legal[:3]==old[0].tolist()
        assert hit[:3]==[prev['hit'][i] for i in OLD]
        assert stable[:3]==old.all(0).tolist()
        for i,j in enumerate(OLD):
            assert steps[i]==prev['steps'][j]
            np.testing.assert_array_equal(q[i,:steps[i]],prev['q'][j][:steps[i]])
    else:
        legal = old[0].tolist()+legal
        stable = old.all(0).tolist()+stable
        hit = [prev['hit'][i] for i in OLD]+hit
    return dict(hit=hit, legal=legal, stable=stable, checked=[keys[i] for i in ids],
                checks=checks, native=keys, rates=batch[keys].tolist(),
                q=[a[:n].tolist() for a,n in zip(q, steps, strict=True)])


def main():
    output = ROOT/'trials.json.gz'
    assert not output.exists()
    assert digest(ROOT/'PROTOCOL.md')==model.LOCK and digest(ARCHIVE)==HASH
    with gzip.open(ARCHIVE) as stream:
        archive = json.load(stream)
    assert all(digest(k)==v for k,v in archive['pins'].items())
    from . import split_pace_native as source, first_states as states
    from . import braking_credit as job, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__), ROOT/'PROTOCOL.md', ARCHIVE, *map(Path, archive['pins']),
             body.MODEL, job.engine.forecast.optics.gap.DATA,
             *[Path(m.__file__) for m in (model, model.meeting, model.prior, source, drive, body)]}
    bank, excluded, _ = direct.training(files)
    games = direct.load(states.states.PANELS[0], files)['games']
    fixed, ids = model.pace.practice(bank, games)
    memory = fixed.copy()
    assert len(ids)==24 and len(fixed)==159
    arm, shift = body.Arm(), job.engine.load_shift()
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    budget = model.prior.learn(games, hand.limits)[0]['learned']
    rows = []
    wide = 0
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for (panel, (s,p,tick,j,r,h)), prev in zip(source.cases(files,states),
                                                      archive['rows'], strict=True):
                if cpu()>274:
                    break
                assert j and not s['received'] and not s['latch']
                assert p['card']['id']==prev['id'] and prev['id'] not in excluded|ids
                assert j==prev['leg'] and panel==prev['panel']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                lead = r['tick']-tick
                assert lead==prev['lead'] and 0<lead<=26
                start = cpu()
                tape, rates, radius, fits = model.commands(
                    fixed, memory, np.array(h['x']), lead, np.array(r['choice']['f']),
                    np.array(h['ref'][:5]), r['revision'], bank, budget, hand.limits, arm, shift)
                elapsed = cpu()-start
                np.testing.assert_array_equal(rates[:3], np.array(prev['prediction'])[list(OLD)])
                for i,k in enumerate(OLD):
                    n = prev['steps'][k]
                    np.testing.assert_array_equal(tape[i,:n], prev['rates'][k][:n])
                result = grade(job, env, t, cut, tape, prev)
                rows.append(dict(id=prev['id'], leg=j, panel=panel, prior=len(memory)-1,
                                 lead=lead, radius=radius, rates_pred=rates.tolist(), fits=fits,
                                 solve=elapsed, **result))
                wide += bool(fits)
                if len(rows)%20==0 or len(rows)==113 or wide<=2 and fits:
                    print(len(rows),wide,round(cpu(),2),round(elapsed,3),flush=True)
    finally:
        arena.close()
        stock.close()
    payload = dict(rows=rows, budget=budget.tolist(), pins=pins(files), cpu=cpu())
    raw = json.dumps(payload, separators=(',',':'), allow_nan=False).encode()
    with output.open('xb') as stream:
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print(len(rows),wide,cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
