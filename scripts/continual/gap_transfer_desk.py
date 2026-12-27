"""CL1652. Can the public real traces exercise this single-miss rule at all?"""
import csv
from hashlib import sha256
from io import StringIO
from itertools import groupby
import json
from pathlib import Path
import subprocess

ROOT = Path('artifacts/cl1652_gap_transfer')
SOURCE = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv'


def check(rows):
    events = []
    for key,group in groupby(rows,key=lambda row:row['id']):
        batch = list(group)
        for i,r in enumerate(batch):
            if r['ball_radius_ratio'] or float(r['read_ms'])<0:
                continue
            a = batch[i-1] if i else None
            b = batch[i+1] if i+1<len(batch) else None
            evidence = dict(id=int(key),missing=float(r['frame_ms']),span=None,pair=False)
            if a and b and a['ball_radius_ratio'] and b['ball_radius_ratio']:
                dt = float(b['frame_ms'])-float(a['frame_ms'])
                evidence.update(span=round(dt,2),first=a,last=b,pair=bool(40<=dt<=85
                    and b['face']=='1' and b['wrist']=='1' and 0<=float(b['read_ms'])-float(b['frame_ms'])<=68))
            events.append(evidence)
    return dict(total=len(rows),active=sum(float(r['read_ms'])>=0 for r in rows),
                gaps=events,possible=sum(r['pair'] for r in events))


def replay():
    raw = subprocess.check_output(['git','show',SOURCE])
    return dict(git={SOURCE:sha256(raw).hexdigest()},**check(list(csv.DictReader(StringIO(raw.decode())))))


if __name__=='__main__':
    with (ROOT/'desk.json').open('x') as f:
        json.dump(replay(),f,allow_nan=False,indent=2)
        f.write('\n')
