"""CL373. Score readiness for a second movement, including absent observations."""
from collections import Counter
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tool_frame as skill,tool_frame_capture as job,impulse_roll as roll
from .tool_frame_capture import ROOT,MOUNTS,_read,_write,digest

controls = job.capture.cap
optics = skill.sensor.trial.old


def sample(arm,shift,r):
    t = r['req']['tick']
    history = r['obs'][t:t+round(r['req']['clock'])+12]
    return skill.estimate(arm,shift,history)


def measure(rows,mount):
    target = skill.unit(mount)
    def distance(y):
        return float(np.arccos(np.clip(target@skill.unit(y),-1.,1.)))
    for r in rows:
        m = r['reading']
        y = m['angles'] if m else [0.,0.]
        r['error'] = np.subtract(y,mount).tolist()
        r['model'] = distance(y)
        r['reset'] = distance([0.,0.])
        r['roll'] = distance([r['scalar'],0.])
    def part(group):
        used = [r for r in group if r['reading']]
        def median(g,k):
            return float(np.median([r[k] for r in g])) if g else None
        return dict(n=len(group),seen=len(used),axes=dict(Counter(str(r['reading']['axis']) for r in used)),
              all={k:median(group,k) for k in ('model','reset','roll')},observed=median(used,'model'),
              signed=np.median([r['error'] for r in used],axis=0).tolist() if used else None)
    total = part(rows)
    values = total['all']
    return dict(total=total,won=part([r for r in rows if r['side']]),
                fault=part([r for r in rows if r['hit'] and not r['side']]),
                missed=part([r for r in rows if not r['hit']]),
                ready=total['seen']>=10 and values['model']<min(.035,values['reset'],values['roll']))


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    arm = body.Arm()
    shift = optics.load_shift()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,optics.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (job,skill,skill.sensor,skill.sensor.optical,
           skill.sensor.optical.sensor,optics,optics.forecast.optics,body,controls,roll))
    cards = job.design(files)
    groups = []
    cpu = 0.
    for folder,mounts in ((ROOT,MOUNTS),(controls.ROOT,[(v,0.) for v in controls.ANGLES])):
        for slot,mount in enumerate(mounts):
            path = folder/f'live-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            if folder==ROOT:
                cpu += d['cpu']
            rows = []
            for r,(card,_,sign) in zip(d['rows'][:16],cards,strict=True):
                assert (r['id'],r['req']['sign'])==(card['id'],sign)
                m = sample(arm,shift,r)
                scalar = roll.angle(arm,np.array(m['q']),np.array(m['jump'])) if m else 0.
                rows.append(dict(id=r['id'],reading=m,hit=r['hit'],side=r['side'],scalar=scalar))
            groups.append(dict(mount=list(mount),rows=rows,**measure(rows,mount)))
    return dict(groups=groups,cpu=cpu+process_time()-start,passed=all(g['ready'] for g in groups[:4]),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    print(d['passed'],d['cpu'])
    for r in d['groups']:
        print(r['mount'],r['total'],r['won']['n'],r['fault']['n'])
