"""Exploratory CL1695 sequential check on the fixed two-decision archive."""
import json
from pathlib import Path
from time import process_time

from .drift_evidence_score import ROOT, digest


def choose(row):
    for key in ('one','two'):
        if row[key] and row[key]['stable']:
            return key
    return None


def check(rows):
    eligible = [r for r in rows if r['target'] and all(r[k] and r[k]['read'] < r['target']['second']
                                                       for k in ('one','two'))]
    entries = []
    for r in eligible:
        k = choose(r)
        if k is None:
            continue
        entries.append(dict(id=r['id'], cue=k, budget=r['target']['second']-r[k]['read'],
                            correct=r['target']['drift']*r[k]['forecasts']['fall']>0))
    return dict(eligible=len(eligible), abstain=len(eligible)-len(entries), calls=entries,
                correct=sum(e['correct'] for e in entries),
                timelyRight=[sum(e['budget']>=100+d and e['correct'] for e in entries)
                             for d in (40.,86.64)])


def main():
    files = [ROOT/'results.json',ROOT/'ORDER.md',Path(__file__)]
    data = {k:check(v) for k,v in json.loads(files[0].read_bytes())['rows'].items()}
    for k,r in data.items():
        print(k,r['eligible'],r['abstain'],r['correct'],r['timelyRight'])
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f.read_bytes()) for f in files}
    with (ROOT/'order.json').open('x') as f:
        json.dump(dict(panels=data,pins=pins,cpu=process_time()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
