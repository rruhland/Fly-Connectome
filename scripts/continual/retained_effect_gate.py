"""CL1686. Read either of two response observers sharing actual movement."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import early_material as cue, retained_effect_screen as screen
from .retained_effect_screen import ROOT, film, memory, run, law, fork, motor, src, ref

LOCK = '196b47346fc6a56dc9c4fa085521ad2d944166847a69e9b2eb8c47d74c4d5a69'
BASE = '9f4210324bfcea1f7bbed35f7f208480dfe7a293cf5aaaaa7a12ca5f3187abdf'
MODES = ('carry', 'reset', 'energy', 'cold', 'reverse', 'revision', 'future')


def masks(n, energy, revised):
    """True reads the fresh observer. Future is a diagnostic upper comparison."""
    t = np.arange(n)
    early, strong = energy
    late, lively = revised
    return np.stack((t < 0, t >= 0, (t >= early) & strong, (t < early) | strong,
                     (t >= early) & (not strong), (t >= late) & lively, np.full(n, lively)))


@contextmanager
def dual():
    """Compile the original motor with a parallel response readout in a temporary file."""
    original = run.CPP.read_text()
    fresh = ','.join(format(x, '.17g') for x in run.start(1)[0])
    key = 'Controller actor;'
    decision = 'auto now=actor.decision(model,enc,t<stop?x+(j*(stop-start)+t-start)*35:nullptr,\n                                        policy,learning,detail?receipt+3:nullptr);'
    assert original.count(key) == 1 and original.count(decision) == 1
    code = original.replace(key, key+' Observer cold={'+fresh+'};').replace(decision, '''
        double features[35];
        const double *read=nullptr;
        bool select=false;
        if(t<stop){
            std::copy_n(x+(j*(stop-start)+t-start)*35,35,features);
            select=features[0]<0;
            features[0]=std::abs(features[0]);
            read=features;
        }
        // Both models learn from the executed prefix. Only one command
        // and its velocity enter the next control step.
        Controller other=actor;
        auto now=actor.decision(model,enc,read,policy,learning,detail?receipt+3:nullptr);
        auto alternative=other.decision(cold,enc,read,policy,learning,select && detail?receipt+3:nullptr);
        if(select){actor=other;now=alternative;}
    ''')
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'dual.cpp'
        path.write_text(code)
        with patch.object(run, 'CPP', path), run.runtime() as play:
            yield play


def history(play, sim, batch, fit, raw, checks):
    indices = {k: i for i, k in enumerate(MODES)}
    state = run.start(len(MODES))
    for e, record in zip(batch, raw, strict=True):
        r = e['r']
        n = len(e['frames'])
        if n:
            times, cues = cue.observe(record['trace'])
            assert times['start'] == record['trace'][16+r['start']]['i']
            assert times['revision'] == record['trace'][16+e['cut']]['i']
            a = times['energy']-times['start']
            b = e['cut']-r['start']
            gates = masks(n, (a, cues['energy'] > cue.CUT), (b, e['ratio'] > cue.CUT))
        else:
            gates = np.zeros((len(MODES), 0), bool)
            times, cues = {}, {}
        x = np.repeat(screen.actions(e, fit), len(MODES), axis=0)
        # Negative sign transports one binary selection. The motor receives
        # the original unsigned acceleration limit after unpacking.
        x[:, :, 0] *= np.where(gates, -1, 1)
        before = state.copy()
        u, q = play(e['p'][0], e, x, state, detail=True)
        motor.check_commands(e, u)
        np.testing.assert_array_equal(u[0], e['tape'])
        scores, y = screen.grade(sim, e, u, 0)
        table = screen.detail(e, u, q, y, indices, scores)
        for k in ('carry', 'reset'):
            assert table[k] == checks[r['seed']]['table'][k]
        if n:
            start = r['start']
            delta = run.STEP*np.diff(u[:, start-1:-1, 1:4], axis=1)
            np.testing.assert_allclose(memory.update(before, delta, q[:, start:, 6:]), state,
                                       rtol=0, atol=1.e-9)
        table['fixed'] = checks[r['seed']]['table']['fixed']
        yield dict(seed=r['seed'], panel=e['panel'], group=r['group'], offer=r['offer'], level=e['p'][0][109],
                   table=table, times=times, cues=cues)


def main():
    plan, phase, base = ROOT/'READ.md', ROOT/'phase.json.gz', ROOT/'results.json.gz'
    assert sha256(plan.read_bytes()).hexdigest() == LOCK and sha256(phase.read_bytes()).hexdigest() == BASE
    study = json.loads(gzip.decompress(base.read_bytes()))
    assert src.pins(list(map(Path, study['pins']))) == study['pins']
    checks = {r['seed']: r for r in study['rows']}
    files = [plan, base, phase, Path(__file__), Path(cue.__file__)]
    rows, stats = [], {}
    with dual() as play, law.runtime(fork) as sim:
        for panel, source in film.PANELS.items():
            fit = json.loads((source.ROOT/'fit.json').read_bytes())
            for g, batch in enumerate(film.histories(files, panel)):
                raw = json.loads(gzip.decompress((source.ROOT/f'tree-{g}.json.gz').read_bytes()))[:-1]
                rows.extend(history(play, sim, batch, fit, raw, checks))
            with patch.object(screen, 'MODES', (*MODES, 'fixed')):
                stats[panel] = screen.summary([r for r in rows if r['panel'] == panel])
            print(panel, {k: v['hits'] for k, v in stats[panel].items()})
    with (ROOT/'read.json.gz').open('xb') as f:
        record = dict(rows=rows, stats=stats, pins=src.pins(files), cpu=ref.job.cpu())
        f.write(gzip.compress(json.dumps(record, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
