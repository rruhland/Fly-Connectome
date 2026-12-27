"""CL1763. Compare calibration coverage to the first-opportunity policy."""
import json
from pathlib import Path
from time import process_time

from . import proposal_calibration as policy, prefix_calibration_screen as earlier
from .prefix_calibration_screen import parent, source
from .proposal_calibration import ROOT

SCREEN = ROOT/'screen.json'


def main():
    rule = ROOT/'PROTOCOL.md'
    assert source.digest(rule)==policy.LOCK
    old = json.loads(earlier.SCREEN.read_text())['panels']
    panels = {}
    for k,path in earlier.PANELS.items():
        actual = policy.screen(parent.read(path)['games'])
        first = old[str(k)]['blocks'][-1]
        panels[k] = dict(rows=actual,switches=sum(len(row['switches']) for row in actual),
                         starts=sum(bool(row['switches']) for row in actual),
                         prior=first['kept']['n'],now=actual[-1]['kept']['n'],all=first['all']['n'],
                         weight=(actual[-1]['kept']['denominator']-1)/(first['all']['denominator']-1))
        print(k,{name:v for name,v in panels[k].items() if name!='rows'})
    a = panels[930]
    advance = a['starts']>=2 and a['now']>=a['prior']
    paths = [rule,earlier.SCREEN,Path(__file__),*earlier.PANELS.values(),
             *[Path(m.__file__) for m in (policy,policy.age,policy.scalar,parent,source,earlier)]]
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in paths}
    with SCREEN.open('x') as f:
        json.dump(dict(panels=panels,advance=advance,pins=pins),f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    print('advance',advance,'cpu',process_time())


if __name__=='__main__':
    main()
