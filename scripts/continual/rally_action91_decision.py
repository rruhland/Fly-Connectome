"""CL2091. Audit the support rule against both the ordinary and unconditional movements."""
from pathlib import Path
import json
from . import rally_action91_support as selection, rally_action91_report as report
from .rally_action91_support import ROOT,first,review,previous,trial

OUTPUT = ROOT/'support.json'


def selected():
    evidence = first.old.verify(selection.SOURCE)
    rows = evidence['rows']
    for r,d in zip(first.history.read(previous.OUTPUT)['rows'],evidence['decisions'],strict=True):
        s = r['sample']
        assert s['panel']==d['panel'] and s['index']==d['index']
        r['values'] = {k:r['values'][k] for k in ('archive','frozen')}
        r['decision'] = d['decision']
        rows.append(r)
    for r in rows:
        r['values']['supported'] = r['values'][r['decision']['source']]
    return rows


def main():
    files = {Path(__file__),Path(selection.__file__),Path(report.__file__),Path(report.metrics.__file__),
             selection.SOURCE,previous.OUTPUT,review.AUDIT}
    rows = selected()
    census = json.loads(review.AUDIT.read_bytes())['field']
    field = rows[72:]
    groups = {k:[r for r in rows if report.key(r)[0]==k]
              for k in ('reuse','later',*review.ROLES)}
    groups.update(development=rows[:72],field=field,distinct=report.distinct(field,census),all=rows)
    summary = {}
    for name,group in groups.items():
        result=report.summarize(group)
        summary[name] = dict(results=result,reissued=sum(r['decision']['writes'] for r in group),
            fallback=[report.key(r) for r in group if not r['decision']['use']])
        print(name,len(summary[name]['fallback']),{k:(v['wins'],v['stable'],v['early']['wins'],
              v['clear']['negative'],len(v['vs_old']['nominal']['lost'])) for k,v in result.items()})
    trial.save(OUTPUT,files,panels=summary)


if __name__=='__main__':
    main()
