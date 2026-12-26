"""Compare a saved side-camera log with the same simulated cases across controllers."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import subprocess

from . import desk_landmarks as eye,desk_coverage as coverage,return_track as optical

ROOT = Path(__file__).resolve().parents[2]/'artifacts'
PANELS = {'cl1164_short_margin':('wide','startup'),'cl1165_fast_flights':('mean','lower','fixed'),
          'cl1166_linked_impacts':('linked','initial'),'cl1167_mount_reserve':('grip','last')}
NOTICE = ('Retrospective image similarity only. Hit counts are simulated on fixed histories. '
          'This cannot authorize a release or predict a real success rate.')


def compare(data,ref,adjacent=False):
    if not {'id','frame_ms','read_ms','dx_r','gap_r'}<=set(csv.DictReader(StringIO(data)).fieldnames or []):
        raise ValueError('Expected Desk 65 optical.csv columns')
    book = ref['strict' if adjacent else 'standard']['episodes']
    profiles = {int(k):v for k,v in book.items() if v}
    rows = {}
    for key,marks in optical.read(StringIO(data)):
        if not key or key in rows:
            raise ValueError('Use distinct contiguous activation IDs')
        check = optical.spot.Drop(optical.spot.History())
        for m in marks:
            check.observe(m.read,m.frame,m.gap,m.dx)
        visible = [m for m in marks if m.read>=0]
        p = eye.landmarks(visible)
        if not p or (adjacent and p!=eye.landmarks(visible,adjacent=True)):
            rows[key] = dict(issue='Missing or interrupted pair of visible lows',matches=[])
            continue
        ranking = sorted((coverage.distance(p,v),s) for s,v in profiles.items())
        gap,seed = ranking[0]
        delta = {f:p[f]-profiles[seed][f] for f in coverage.FEATURES}
        rows[key] = dict(observed=p,closest=seed,distance=gap,delta=delta,
                         matches=[s for d,s in ranking if d<=1+1e-8])
    if not rows:
        raise ValueError('No camera samples')
    return rows


def grade(rows,ids):
    cases = {r['seed']:r['active'] for r in rows}
    if len(cases)!=len(rows) or not ids<=cases.keys():
        raise ValueError('Inconsistent simulation roster')
    def summary(selected):
        v = [cases[k] for k in selected]
        return dict(n=len(v),second=sum(bool(x[1:2]) and x[1] for x in v),
                    pairs=sum(x[1:3]==[True,True] for x in v),hits=sum(map(sum,v)))
    return dict(matched=summary(ids),other=summary(cases.keys()-ids),all=summary(cases))


def report(data,adjacent=False):
    def load(name):
        return json.loads((ROOT/name/'results.json').read_text())
    reference = load('cl1164_short_margin')['statistics']['wide']['details']['observations']
    rows = compare(data,reference,adjacent)
    ids = {s for r in rows.values() for s in r['matches']}
    roster = set(map(int,reference['standard']['episodes']))
    scores = {}
    for name,roles in PANELS.items():
        groups = load(name)['groups']
        for k in roles:
            if {r['seed'] for r in groups[k]}!=roster:
                raise ValueError('Expected identical simulated seeds')
            scores[k] = grade(groups[k],ids)
    return dict(rows=rows,adjacent=adjacent,seeds=sorted(ids),scores=scores,notice=NOTICE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?',type=Path,help='Saved optical.csv in Desk 65 format')
    parser.add_argument('--adjacent',action='store_true',help='Require adjacent samples confirming each low')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        data = args.csv.read_text(encoding='utf-8-sig') if args.csv else subprocess.check_output(
            ['git','show',eye.DESK],cwd=ROOT.parent,text=True)
        result = report(data,args.adjacent)
    except (OSError,subprocess.CalledProcessError,csv.Error,TypeError,KeyError,ValueError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(result,allow_nan=False))
        return
    print(NOTICE)
    for key,r in result['rows'].items():
        if 'issue' in r:
            print(key,r['issue'])
            continue
        p = r['observed']
        text = f"{len(r['matches'])} matches" if r['matches'] else 'outside reference'
        print(f"{key}  {p['interval_ms']:.0f} ms  drift {p['drift_r']:+.2f} radii  "
              f"rise {p['rise_r']:.2f} radii  {text}  closest {r['closest']}")
    if not result['seeds']:
        print('No covered cases to compare.')
        return
    print(f"Matched simulation subset of {len(result['seeds'])} distinct releases")
    for k,v in result['scores'].items():
        s = v['matched']
        print(f"{k:10}  powered second {s['second']}  pairs {s['pairs']}  hits {s['hits']}")


if __name__=='__main__':
    main()
