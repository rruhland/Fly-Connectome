"""Retrospective paired effects of the table prior and the speed floor."""
from pathlib import Path
from statistics import mean, median
import json
from hashlib import sha256

SOURCE = Path('artifacts/tt1750_changed_contact/summary.json')
ROOT = Path('artifacts/tt1753_first_rise_factors')


def effect(row):
    old,wide,prior,both = [row[k]['error_mm'] for k in
                          ('original','game_free','span_limited','span_free')]
    # Positive values are reductions in mean absolute height error.
    return dict(seed=row['seed'],profile=row['profile'],net=old-both,
                prior_at_original=old-prior,prior_at_wide=wide-both,
                wider_at_original=old-wide,wider_at_span=prior-both,
                interaction=(wide-both)-(old-prior))


def summarize(rows):
    assert len(rows)>1
    keys = ['net','prior_at_original','prior_at_wide','wider_at_original',
            'wider_at_span','interaction']
    dropped = [mean(v['net'] for v in rows if v['seed']!=r['seed']) for r in rows]
    return dict(n=len(rows),mean_mm={k:mean(r[k] for r in rows) for k in keys},
                median_net_mm=median(r['net'] for r in rows),
                leave_one_out_mm=[min(dropped),max(dropped)],
                wins={k:sum(r[k]>0 for r in rows) for k in keys[:-1]})


def analyze():
    data = SOURCE.read_bytes()
    report = json.loads(data)
    assert report['first'] is not None
    rows = list(map(effect,report['rows']))
    return dict(source=sha256(data).hexdigest(),code=sha256(Path(__file__).read_bytes()).hexdigest(),
                rows=rows,all=summarize(rows),profiles={
                    k:summarize([r for r in rows if r['profile']==k])
                    for k in report['by_profile']})


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    out = analyze()
    (ROOT/'summary.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(out['all'])
