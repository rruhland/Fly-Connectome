"""CL1817. Offline comparison of start directions and final cyclic command limits."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path('artifacts/cl1817_motion_reserve')
HARDWARE = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv'
PITCH = ('shoulder','elbow','wrist')
STEP = 360./4096.


def desk(data):
    table = list(csv.DictReader(data.decode().splitlines()))
    def fields(row,k):
        return [float(row[f'{k}_{j}_deg']) for j in PITCH]
    rows = []
    for i in range(51,59):
        history = [r for r in table if int(r['id'])==i]
        a,b = history[0],history[6]
        rows.append(dict(id=i,cmd=fields(a,'cmd'),encoder=np.subtract(fields(b,'enc'),fields(a,'enc')),
                         elapsed=float(b['read_ms'])-float(a['read_ms'])))
    return rows


def start(r):
    t = r['trace']
    i = next((j for j,s in enumerate(t) if s['started']),None)
    c = r['contacts'][0]
    out = dict(seed=r['seed'],speed=c['speed']*1000,rise=c['rise']*1000)
    if i is not None:
        out.update(cmd=np.subtract(t[i]['issued'][1:4],t[i-1]['issued'][1:4]),
                   encoder=np.subtract(t[i+6]['encoder'],t[i]['encoder']),
                   elapsed=1000*(t[i+6]['obs']['now']-t[i]['obs']['now']),
                   lead=1000*(c['time']-t[i]['obs']['now']))
    return out


def summarize(rows):
    good = [r for r in rows if 'cmd' in r]
    def triple(k):
        a = [r[k] for r in good]
        return [float(f(a)) for f in (np.min,np.median,np.max)]
    v = dict(n=len(rows),active=len(good),ms=triple('elapsed'))
    for k in ('cmd','encoder'):
        a = np.stack([r[k] for r in good])
        v[k] = dict(up=int((a<0).all(1).sum()),down=int((a>0).all(1).sum()),
                    median=float(np.median(np.median(a,axis=1))))
    if 'lead' in good[0]:
        v.update(lead=triple('lead'),already=sum(int(r['lead']<=0) for r in good),
                 minimum=float(min(r['rise'] for r in rows)),peak=float(max(r['speed'] for r in rows)))
    return v


def reserve(r):
    end = next((s['obs']['now'] for s in r['trace'] if s['stopped']),float('inf'))
    contacts = r['contacts'][1:7]
    if len(contacts)<6 or any(c['time']>=end or c['speed']<=.05 or c['rise']<.045 for c in contacts):
        return None
    win = [s for s in r['trace'] if s['obs']['now']<contacts[-1]['time']][-10:]
    assert len(win)==10 and all(s['started'] and not s['stopped'] for s in win)
    x = np.array([s['issued'][1:4] for s in win])/STEP
    origin = np.array(r['prefix']['origin'][1:4])/STEP
    np.testing.assert_allclose(x,x.round(),atol=1.e-9,rtol=0)
    x = x.round()
    a,b = abs(np.diff(x,n=2,axis=0)),abs(np.diff(x,axis=0)[1:])
    head = 34.-np.maximum(abs(x[2:]),abs(x[2:]-origin))
    assert head.min()>=0 and a.max()<=4 and b.max()<=8
    return dict(ticks=[s['i'] for s in win[2:]],position=float(head.min()),v=int((b==8).sum()),
                a=int((a==4).sum()),either=int(((a==4)|(b==8)).sum()),
                speed=[c['speed']*1000 for c in contacts],vz=[c['outgoing'][2]*1000 for c in contacts],
                radial=[c['radius']*1000 for c in contacts],rise=[c['rise']*1000 for c in contacts],
                at=contacts[-1]['time'])


def main():
    public = subprocess.check_output(['git','show',HARDWARE])
    files = [ROOT/'PROTOCOL.md',Path(__file__)]
    rooms = dict(desk=desk(public),frequency=[],landing=[])
    spins = {}
    for i,k in ((1812,'frequency'),(1813,'landing')):
        top, = Path('artifacts').glob(f'cl{i}_*')
        kinds = ('active','average','frozen','prior') if i==1812 else ('active',)
        for role in kinds:
            for p in sorted(top.glob(f'{role}-*.json.gz' if i==1812 else '[01]/active-*.json.gz')):
                files.append(p)
                r, = json.loads(gzip.decompress(p.read_bytes()))
                if role=='active':
                    rooms[k].append(start(r))
                if i==1812:
                    point = reserve(r)
                    if point is not None:
                        spins[f"{r['seed']}-{role}"] = point
    assert list(map(len,rooms.values()))==[8,20,48]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    pins[HARDWARE] = sha256(public).hexdigest()
    out = dict(rows=rooms,summary={k:summarize(v) for k,v in rooms.items()},
               cycles=spins,pins=pins,cpu=time.process_time())
    with (ROOT/'results.json').open('x') as f:
        json.dump(out,f,allow_nan=False,default=lambda a:a.tolist())
        f.write('\n')


if __name__=='__main__':
    main()
