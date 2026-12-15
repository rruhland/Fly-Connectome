"""CL136. Check native receipts, direct decisions and launches with no opponent miss."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import prepared_fresh as run, prepared_only_score as check
from .prepared_fresh import ROOT, ROLE, job, _read, _write, digest
from .prepared_only_score import old, pilot


def clean(games):
    rows = []
    for a,b in zip(games['stock'],games['prepared'],strict=True):
        if not any(p['reason']=='opponent_miss' for g in (a,b) for p in g['points']):
            rows.append([a['returns'],b['returns']])
    return dict(n=len(rows),sums=[sum(col) for col in zip(*rows)] if rows else [0,0])


def report():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    limit = old.base.deck.live_wing.w.m.cap.DATA
    files = {Path(__file__),F.BANK,body.MODEL,limit,old.sensor.entry.DATA,run.DECK}
    files.update(Path(o.__file__) for o in (run,check,run.candidate,pilot,job,old,old.audit,
                                           pilot.before,run.trace,run.trace.replay,pilot.precision))
    allocation = _read(run.DECK)
    run.validate(allocation['deck'])
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    with np.load(F.BANK) as f,np.load(limit) as l,np.load(old.sensor.entry.DATA) as z:
        bank,limits,shift = dict(f),l['limits'],z['shift']
    games,checks = {},{}
    motor = job.Motor()
    with run.context(), patch.object(pilot,'audit',check.audit):
        games['stock'],elapsed,n = pilot.before.game_set('stock',body.Arm(),shift,F,bank,limits,files)
        checks['stock'] = dict(cpu=elapsed,active=n)
        games['prepared'],checks['prepared'] = pilot.group(ROLE,files,motor,F,bank,limits)
    panels = {k:old.audit.summarize(v) for k,v in games.items()}
    comparison = check.compare(games,panels,'stock')
    sensitivity = clean(games)
    return dict(panels=panels,comparison=comparison,checks=checks,clean=sensitivity,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['checks'],out['clean'])
    for k,v in out['panels'].items():
        print(k,{n:r for n,r in v.items() if n not in ('movement','bounce')})
    print({k:v for k,v in out['comparison'].items() if k!='records'})
