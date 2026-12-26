"""Locate actual and missed abrupt joint reversals in saved Desk 65 recordings."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import arm_profile as tool
from .cross_axis import STEP


def events(key,rows):
    for i,r in enumerate(rows):
        for j,name in enumerate(tool.logs.AXES):
            prior = rows[i-1]['change'][j] if i else 0.
            y,p = r['change'][j],r['prediction'][j]
            eligible = abs(round(prior/STEP))>=2
            actual = eligible and prior*y<0 and abs(round(y/STEP))>=2
            predicted = eligible and prior*p<0 and abs(p)>=2*STEP
            yield dict(id=key,interval=i,axis=name,at=r['at'],held=r['held'],eligible=eligible,
                       prior=prior,change=y,prediction=p,actual=actual,called=predicted)


def summary(events):
    def group(v):
        return dict(n=len(v),eligible=sum(e['eligible'] for e in v),
                    reversals=sum(e['actual'] for e in v),
                    correct=sum(e['actual'] and e['called'] for e in v),
                    false=sum(e['called'] and not e['actual'] for e in v),
                    same_sign=sum(e['actual'] and e['change']*e['prediction']>0 for e in v),
                    mae=sum(abs(e['change']-e['prediction']) for e in v)/len(v) if v else None)
    return dict(all=group(events),held=group([e for e in events if e['held']]),
                changed=group([e for e in events if not e['held']]),
                early=group([e for e in events if e['interval']<5]),
                turns=group([e for e in events if e['actual']]),
                events=[e for e in events if e['actual'] or e['called']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('readings',type=Path)
    parser.add_argument('--resume',type=Path,help='Earlier arm profile to read without writing changes')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        saved = json.loads(args.resume.read_text()) if args.resume else None
        if args.resume and saved is None:
            raise ValueError('Empty profile')
        profile = tool.Profile(saved)
        source = StringIO(args.readings.read_text(encoding='utf-8-sig'))
        report = summary([e for key,tape in tool.logs.read(source) for e in events(key,profile.follow(tape))])
    except (OSError,ValueError,TypeError,KeyError,csv.Error,OverflowError,np.linalg.LinAlgError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=tool.NOTICE,**report),allow_nan=False))
        return
    print(tool.NOTICE)
    for k in ('all','held','changed'):
        r = report[k]
        print(f"{k.title()} targets, {r['correct']} of {r['reversals']} abrupt reversals predicted, "
              f"{r['false']} false calls across {r['eligible']} opportunities.")
    for e in report['events']:
        verdict = ('hit' if e['called'] else 'miss') if e['actual'] else 'false call'
        print(f"{e['id']}  {e['at']:.1f} ms  {e['axis']}  {verdict}  "
              f"previous {e['prior']:+.3f}°  predicted {e['prediction']:+.3f}°  observed {e['change']:+.3f}°")


if __name__=='__main__':
    main()
