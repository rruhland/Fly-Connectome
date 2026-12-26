"""Read-only replay of paired Desk 65 camera and arm CSVs. No device dependencies."""
import argparse
import csv
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import subprocess

from . import return_spot

SOURCE = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
PITCH = ('cmd_shoulder_deg','cmd_elbow_deg','cmd_wrist_deg')


def readings(stream):
    rows = {}
    for row in csv.DictReader(stream):
        samples = rows.setdefault(row['id'],[])
        t,lift,*angles = [float(row[k]) for k in ('read_ms','lift_mm',*PITCH)]
        if not all(map(isfinite,(t,lift,*angles))) or (samples and t<=samples[-1][0]):
            raise ValueError('Expected finite, chronological encoder readings per attempt')
        samples.append((t,lift,angles))
    return rows


def at_low(samples, stamp):
    """Centered difference at a host image stamp. No exposure time correction."""
    if stamp is None or not samples:
        return None
    i = min(range(len(samples)),key=lambda j:abs(samples[j][0]-stamp))
    if i==0 or i==len(samples)-1:
        return None
    a,b,c = samples[i-1:i+2]
    if not a[0]<=stamp<=c[0] or max(c[0]-b[0],b[0]-a[0])>55:
        return None
    return dict(read_ms=b[0],lift_mm=b[1],speed_mm_s=1000*(c[1]-a[1])/(c[0]-a[0]),
                same_pitch_targets=a[2]==b[2]==c[2])


def review(optical,joints):
    rows = return_spot.replay(optical)
    arm = readings(joints)
    if not rows or not rows.keys() & arm.keys():
        raise ValueError('Missing matching optical and joint attempt IDs')
    for key,r in rows.items():
        samples = arm.get(key,[])
        r['motion'] = {phase:at_low(samples,r.get(phase+'_ms')) for phase in ('first','second')}
    return dict(attempts=rows,summary=return_spot.summary(rows.values()))


def display(report):
    print('Camera replay only. Positive image offsets point right.')
    print('Positions in held ball radii. Encoder-based lift speed in mm/s at host frame times.')
    print('Drop     Earlier   Predicted   Seen     First speed   Second speed   Pitch targets near second')
    for key,r in report['attempts'].items():
        def fmt(x):
            return 'unknown' if x is None else f'{x:+.2f}'
        x = r.get('forecast',{}).get('online')
        one,two = (r['motion'][k] for k in ('first','second'))
        speeds = [fmt(v['speed_mm_s'] if v else None) for v in (one,two)]
        status = 'unknown' if not two else 'unchanged' if two['same_pitch_targets'] else 'changed'
        print(f"{key:8} {r['n']:7} {fmt(x):>11} {fmt(r.get('target')):>7} "
              f"{speeds[0]:>13} {speeds[1]:>14}   {status}")
    s = report['summary']
    print(f"Optical returns scored on {s['usable']} of {s['attempts']} logged attempts.")
    if (v:=s['later'])['n']:
        print(f"Later mean absolute error with memory {v['online']:.2f}, first only "
              f"{v['first']:.2f}, unchanged position {v['fixed']:.2f}.")
    print('Unknown means insufficient paired data. Speed is approximate. No contact or safety verdict.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',help='Local folder with optical.csv and readings.csv')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    def load(name):
        if args.folder:
            return (args.folder/name).read_text(encoding='utf-8-sig')
        return subprocess.check_output(['git','show',SOURCE+name],text=True)
    report = review(StringIO(load('optical.csv')),StringIO(load('readings.csv')))
    if args.json:
        print(json.dumps(report,allow_nan=False))
    else:
        display(report)


if __name__=='__main__':
    main()
