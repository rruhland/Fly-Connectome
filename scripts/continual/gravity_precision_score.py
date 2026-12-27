"""CL1729. Public Desk and matched simulation resolution comparison."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

from . import gravity_precision as fit, resting_pitch_score as prior

ROOT = Path('artifacts/cl1729_gravity_precision')
OUT = ROOT/'results.json.gz'


def run():
    files = {Path(__file__), ROOT/'PROTOCOL.md', prior.OUT,
             *(Path(m.__file__) for m in (fit, prior, fit.resting_pitch, fit.grant_clock,
                                         fit.desk_rise, fit.desk_impulse))}
    pins = {}
    def read(key):
        path = fit.desk_impulse.DESK+key+'.csv'
        raw = subprocess.check_output(['git', 'show', path])
        pins[path] = sha256(raw).hexdigest()
        return list(csv.DictReader(raw.decode().splitlines()))
    source = [read('optical'), read('readings')]
    measurements = []
    for i in range(51, 59):
        groups = [[r for r in rows if int(r['id']) == i] for rows in source]
        observations = fit.desk(*groups)
        measurements.append(dict(id=i, **observations))
    desk = {mode:{arc:{k:fit.support(measurements,mode,arc,k) for k in methods}
                  for arc, methods in measurements[0][mode].items()} for mode in ('raw', 'kept')}
    lookup = json.loads(gzip.decompress(prior.OUT.read_bytes()))
    index = {r['seed']:r for r in lookup['rows']}
    simulation = []
    for panel, folder in prior.TEST.items():
        for g in range(4):
            path = ROOT.parent / f'{folder}-{g}.json.gz'
            files.add(path)
            assert sha256(path.read_bytes()).hexdigest()==lookup['pins'][str(path)]
            for row in json.loads(gzip.decompress(path.read_bytes()))[:-1]:
                result = fit.compare(row, index[row['seed']])
                simulation.append(dict(panel=panel, **result))
    assert len(simulation) == 72
    def stats(rows):
        out = {}
        for key in rows[0]['errors']:
            errs = [r['errors'][key] for r in rows if r['errors'][key] is not None]
            out[key] = dict(n=len(errs), mae=mean(errs) if errs else None,
                            within=sum(e <= .5 for e in errs))
        return out
    simulated = {panel:stats([r for r in simulation if r['panel']==panel]) for panel in prior.TEST}
    simulated['all'] = stats(simulation)
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    return dict(pins=pins, desk=desk, measurements=measurements, simulation=simulation, stats=simulated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    data = run()
    blob = json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    if parser.parse_args().record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != blob:
        raise ValueError("Results differ")
    for mode, sections in data['desk'].items():
        for section, models in sections.items():
            print(mode, section, models['relative'])
            print('alternatives', [(k, m['supported'], round(m['median'] or 0., 2), m['fit'])
                                    for k,m in models.items()])
    print(data['stats'])


if __name__=='__main__':
    main()
