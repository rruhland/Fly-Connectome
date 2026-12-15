"""CL244. Apply CL226's matched history interventions to the CL242 readout."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import recall_games as live, arrival_writes as experiment, arrival_write_score as score
from .arrival_games import digest, _read, _write

ROOT = Path('artifacts/cl244_recall_writes')


def collect(panel):
    path = ROOT/f'panel-{panel}.json'
    with live.context(), patch.multiple(experiment, ROOT=ROOT, motor=live.motor):
        experiment.run_panel(panel)
    row = _read(path)
    for f in (Path(__file__), Path(live.__file__), Path(live.motor.prior.__file__), live.ROOT/'export.json'):
        row['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    _write(path, row)


def report():
    with patch.object(score, 'ROOT', ROOT):
        result = score.report()
    for i, panel in enumerate(result['panels']):
        games = _read(live.ROOT/f'panel-{i}/results.json')
        for role in ('frozen', 'online'):
            first = [r for r in games['checks'][role]['records'] if r['leg']==1]
            assert len(first)==panel['n']==len(set(r['game'] for r in first))
            assert sum(r['paid'] for r in first)==panel['scores'][role]['legal']
    return result


if __name__=='__main__':
    if len(sys.argv)>1:
        collect(int(sys.argv[1]))
    else:
        result = report()
        _write(ROOT/'results.json', result)
        print({k:v for k,v in result.items() if k not in ('panels','pins')})
        for p in result['panels']:
            for k,s in p['scores'].items():
                print(k,s['first'],s['five'],s['hit'],s['legal'],s['stable'],round(s.get('median_mm',0),1),
                      s.get('switches'),s['online_vs']['saved'],s['online_vs']['displaced'])
