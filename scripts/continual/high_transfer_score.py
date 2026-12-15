"""CL134. Recheck complete games, paired comparisons and fresh starts."""
from pathlib import Path
import sys
import numpy as np
from . import high_transfer as run
from .high_transfer import ROOT,job,trace,old,deck,ROLES,before,pilot,_read,_write,digest


def report():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    limit = old.base.deck.live_wing.w.m.cap.DATA
    files = {Path(__file__),F.BANK,body.MODEL,limit,old.sensor.entry.DATA,deck.DECK}
    files.update(Path(o.__file__) for o in (run,pilot,job,old,old.audit,before,trace,trace.replay,pilot.precision))
    deck.validate(_read(deck.DECK)['deck'])
    motor = job.Motor()
    with np.load(F.BANK) as f,np.load(limit) as l,np.load(old.sensor.entry.DATA) as z:
        bank,limits,shift = dict(f),l['limits'],z['shift']
    games,checks = {},{}
    with run.context():
        games['stock'],elapsed,n = before.game_set('stock',body.Arm(),shift,F,bank,limits,files)
        checks['stock'] = dict(cpu=elapsed,active=n)
        for role in ROLES:
            games[role],checks[role] = pilot.group(role,files,motor,F,bank,limits)
    panels = {k:old.audit.summarize(v) for k,v in games.items()}
    contrasts = {x+'_'+y:pilot.compare(x,y,panels,games) for x,y in [('stock','high'),('stock','central'),ROLES]}
    return dict(panels=panels,contrasts=contrasts,checks=checks,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['checks'])
    for k,v in out['panels'].items():
        print(k,{n:r for n,r in v.items() if n not in ('movement','bounce')})
    for k,v in out['contrasts'].items():
        print(k,{n:r for n,r in v.items() if n!='records'})
