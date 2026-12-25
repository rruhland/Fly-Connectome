"""CL1024. Register the side image against predicted displacement in body coordinates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

from . import camera_phase as prior, motion_start as body
from .camera_phase import score,load

ROOT = Path('artifacts/cl1024_body_clock')


def coordinates(q):
    xyz = json.loads(subprocess.check_output(['node',str(body.SCRIPT)],input=json.dumps(q).encode()))
    return [row[1:3] for row in xyz]


def estimate(record):
    coords = coordinates(record['q'])
    rows = [dict(v,original=v['estimate'],estimate=prior.infer(coords,v['frames'])) for v in record['rows']]
    return dict(record,rows=rows)


def grade(data,bias):
    original = [dict(s,rows=[dict(v,estimate=v['original']) for v in s['rows']]) for s in data]
    baseline = prior.grade(original)
    current = prior.grade(data)
    gain = baseline['overall']['fitted']-current['overall']['fitted']
    return dict(baseline=baseline,current=current,gain=gain,
                adjusted=mean(abs(v['original']-bias-v['delay']) for s in data for v in s['rows']),
                passed=current['passed'] and gain>=2)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.SCRIPT,Path(prior.__file__)}
    old = load(prior.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    bias = old['summary']['overall']['bias']
    with ProcessPoolExecutor(4) as pool:
        records,cpu = zip(*pool.map(prior.capture,range(12,24)))
    panels = {}
    for k,rows in [('new',records),('old',old['data'])]:
        data = list(map(estimate,rows))
        panels[k] = dict(data=data,summary=grade(data,bias))
        print(k,panels[k]['summary'])
    result = dict(panels=panels,cpu=sum(cpu)+process_time()-begin,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
