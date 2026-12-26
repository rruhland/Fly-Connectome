"""CL1565. Decisions locked before scoring, optical feedback in recording order."""
from pathlib import Path

import numpy as np

from . import optical_uncertainty as rule, packet_calibration_archive as source
from .packet_calibration_archive import cal,archive


def decisions(games,practice):
    reader = rule.Reader(practice)
    sums = np.zeros(2)
    rows = {}
    for i,j,f,v,sample,label in source.examples(games):
        assert sample is not None and label is not None
        evidence = v['weight']*np.array(v['delta'])
        np.testing.assert_allclose(source.gain(sums),v['gain'],rtol=0.,atol=1.e-12)
        if v['length']<=4:
            old = f+v['gain']*evidence
            scores = reader.read(old,sample)
            forecasts = dict(rolling=old,unit=f+evidence,raw=sample[0],
                             online=reader.online.fit.predict(sample))
            rows[i,j] = dict(scores=scores,routes=rule.routes(scores),
                forecasts={k:x.tolist() for k,x in forecasts.items()},
                label=label,first=not any(k==i for k,l in rows))
        x = evidence[:3]/cal.SCALE[:3]
        y = np.subtract(label,f)[:3]/cal.SCALE[:3]
        sums += np.array([x@y,x@x])
        reader.observe(sample,label)
    return rows


def schedules(paths,files):
    files.update(Path(m.__file__) for m in (source,archive,rule,cal,cal.cam))
    protocol = rule.ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==rule.LOCK
    prior = archive.DATA/source.PANELS[486]
    files.update((Path(__file__),protocol,prior,*paths.values()))
    practice = rule.Model()
    starts = lambda gs:{p['card']['id'] for g in gs for p in g['points']}
    examples = archive.read(prior)['games']
    for *_,sample,label in source.examples(examples):
        practice.observe(sample,label)
    assert len(practice.errors)==93
    used = starts(examples)
    result = {}
    for panel,path in paths.items():
        games = archive.read(path)['games']
        assert used.isdisjoint(starts(games))
        result[panel] = decisions(games,practice)
    return result
