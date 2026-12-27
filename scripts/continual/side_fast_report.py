"""CL1796. Recompute percentile tables and exact comparisons without camera rendering."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

from . import side_fast_bench as bench

ROOT = bench.ROOT


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def tables(data):
    timings = data['timings']
    scores = bench.stats(timings)
    assert scores == data['summary']
    out = [f"## Logical processor {data['cpus'][0]}", '',
           '| Measurement | Method | Clock | Calls | Median | p95 | p99 | Maximum | Over 4 ms |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for metric in ('lookup','read','setup'):
        for clock in ('wall','cpu'):
            for method in ('prior','fast'):
                a = scores['overall'][metric][method][clock]
                values = ' | '.join(f'{x:.3f}' for x in a['ms'])
                out.append(f"| {metric} | {method} | {clock} | {a['n']} | {values} | {a['over4']} |")
    out += ['', '### Extra read by scene', '',
            '| Drop | Method | Wall median | Wall p99 | Wall maximum | Wall over 4 ms | CPU median | CPU p99 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for key in sorted(scores['per_seed']):
        for mode in ('prior','fast'):
            a = scores['per_seed'][key]['read'][mode]
            wall, cpu = a['wall']['ms'], a['cpu']['ms']
            out.append(f"| {key} | {mode} | {wall[0]:.3f} | {wall[2]:.3f} | {wall[3]:.3f} | "
                       f"{a['wall']['over4']} | {cpu[0]:.3f} | {cpu[2]:.3f} |")
    return out+['']


def report():
    comparison = ROOT/'comparison.json.gz'
    cases = read(comparison)
    for key, digest in cases['pins'].items():
        assert sha256(Path(key).read_bytes()).hexdigest() == digest
    for scene in cases['scenes']:
        for entry in scene['probes']+scene['history']:
            assert entry['prior'] == entry['fast'] and entry['error']==0
            if 'gates' in entry:
                assert entry['gates'] == entry['second_gates']
            else:
                assert entry['prior_gates'] == entry['fast_gates']
    out = ['# CL1796 timing samples', '',
           'All durations in ms. Wall includes scheduling delays. CPU measures the calling thread. '
           'Setup is the combined cost of five calibration images. The 4 ms allowance applies to the '
           'additional read. Values for the other measurements are shown for context.', '']
    for name in ('timing','timing-repeat'):
        data = read(ROOT/f'{name}.json.gz')
        assert data['comparison'] == sha256(comparison.read_bytes()).hexdigest()
        out.extend(tables(data))
    return '\n'.join(out)


if __name__=='__main__':
    path = ROOT/'TIMING.md'
    data = report()
    if path.exists():
        assert path.read_text() == data
    else:
        with path.open('x') as f:
            f.write(data)
