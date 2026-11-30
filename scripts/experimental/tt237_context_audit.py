"""Descriptive arithmetic from sealed predictions; no new fit or decision."""
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt237_early_choice import ROOT


def main():
    p = _read(ROOT/'held-predictions.json')
    m = _read(ROOT/'measurements.json')
    groups = np.array([r['release'] for r in p])
    target = np.array([r['target'] for r in p])
    truth = np.array([r['compatible'] for r in p])
    prior = np.mean([r['compatible'] for r in m['rows'] if not r['held']])
    out = dict(schema='tt237_descriptive_context_v1',
        sources={str(f): _hash(f) for f in [Path(__file__), ROOT/'held-predictions.json', ROOT/'measurements.json']},
        training_compatibility_prior=float(prior),
        unchanged_training_prior_brier=float(np.mean((prior-truth)**2)),
        note='Descriptive decomposition AFTER the primary result. Centering conditions on recorded identical outgoing shots to distinguish within-shot image signal from mean differences. It cannot be a deployed feature/target correction. No model, threshold, native action or fit is added.',
        within_shot_centered_mae={})
    for name in ('outgoing_only', 'visible_interaction', 'mismatched_interaction'):
        pred = np.array([r['predictions'][name][:5] for r in p])
        error = pred-target
        for g in np.unique(groups):
            error[groups == g] -= error[groups == g].mean(axis=0)
        out['within_shot_centered_mae'][name] = np.mean(abs(error), axis=0).tolist()
    _write(ROOT/'context-audit.json', out)
    print(out['unchanged_training_prior_brier'], out['within_shot_centered_mae'])


if __name__ == '__main__':
    main()
