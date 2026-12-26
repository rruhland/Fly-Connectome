"""CL1347. Withhold all physical labels until after recording an optical estimate."""
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

from . import observed_power as reader, ready_report_score as prior
from .observed_power import report

ROOT = Path('artifacts/cl1347_observed_power')
PANELS = dict(long='cl1336_changing_arm',short='cl1339_short_follow',
              old='cl1343_hand_release/online',old_view='cl1343_hand_release/vision',
              new='cl1346_weak_opening/online',new_view='cl1346_weak_opening/vision')


def record(r):
    inputs = report.native(prior.simulated(r))
    view = next(reader.review([inputs]))['measurements']
    contact = r['contacts'][1] if len(r['contacts'])>=2 else None
    speed = 1000*contact['speed'] if contact else 0.
    rise = 1000*contact['rise'] if contact else 0.
    return dict(seed=r['seed'],found=bool(contact),speed=speed,rise=rise,win=speed>50 and rise>=45,view=view)


def decision(r,delay='40',key='rise_mm'):
    v = r['view'] and r['view'][delay]
    if v is not None:
        return v[key]>=45 and v['speed_mm_s']>50
    return None


def metrics(rows,delay,key):
    seen = [(r,decision(r,delay,key)) for r in rows if decision(r,delay,key) is not None]
    error = [abs(r['view'][delay][key]-r['rise']) for r,y in seen if r['found']]
    return dict(n=len(rows),actual=sum(r['win'] for r in rows),known=len(seen),positive=sum(y for _,y in seen),
                fp=sum(y and not r['win'] for r,y in seen),fn=sum(not y and r['win'] for r,y in seen),
                missing_wins=sum(r['win'] for r in rows if decision(r,delay,key) is None),
                error=mean(error) if error else None)


def contrast(a,b):
    out = dict(gained=0,lost=0,correct=0,opposite=0,missed=0,unavailable=0,false_change=0)
    for r,s in zip(a,b,strict=True):
        assert r['seed']==s['seed']
        u,v = decision(r),decision(s)
        if r['win']==s['win']:
            out['false_change'] += int(None not in (u,v) and u!=v)
            continue
        out['gained' if r['win'] else 'lost'] += 1
        out['unavailable' if None in (u,v) else 'missed' if u==v else 'correct' if u==r['win'] else 'opposite'] += 1
    return out


def main():
    start = process_time()
    reference = json.loads((prior.ROOT/'results.json').read_text())
    blobs = [subprocess.check_output(['git','show',key]) for key in (report.optics.DESK,report.arm.logs.SOURCE)]
    assert list(reference['blobs'].values())==[sha256(b).hexdigest() for b in blobs]
    real = list(reader.review(report.paired(*(StringIO(b.decode('utf-8-sig')) for b in blobs))))
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(reader.__file__),Path(prior.__file__),
             Path(__file__).with_name('opening_replay.py'),prior.ROOT/'results.json',*map(Path,reference['pins'])}
    rows,stats = {},{}
    for name,folder in PANELS.items():
        rows[name] = []
        for g in range(4):
            path = ROOT.parent/folder/'initial'/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows[name].extend(record(r) for r in json.load(f) if r['level'] is not None)
        assert len(rows[name])==32
        stats[name] = {k:metrics(rows[name],d,label) for k,d,label in [
            ('low','10','rise_mm'),('center','40','rise_mm'),('high','70','rise_mm'),('gap','40','gap_mm')]}
        print(name,stats[name]['center'],stats[name]['gap']['error'])
    shifts = {k:contrast(rows[k],rows[k+'_view']) for k in ('old','new')}
    shifts['motor'] = contrast(rows['new'],rows['old'])
    shifts['motor_view'] = contrast(rows['new_view'],rows['old_view'])
    result = dict(rows=rows,desk=real,stats=stats,contrasts=shifts,blobs=reference['blobs'],
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(shifts,result['cpu'])


if __name__=='__main__':
    main()
