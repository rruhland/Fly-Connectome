"""CL1731. Learn the incremental award of changing the strike on paired practice."""
from math import exp, fsum, hypot

SCALE = .015
WARNING = .055
MODES = ('ordinary', 'refit', 'prior_risk', 'frozen', 'paired', 'reset', 'cold',
         'rotated', 'gap_only', 'fit_only', 'absolute')


def predict(history, gap, radius, mode):
    """Each record gives two forecasts and two nominal binary awards."""
    if mode not in MODES or mode in ('ordinary', 'refit', 'prior_risk'):
        raise ValueError(mode)
    if not history:
        return 0., None
    distances = [hypot(0. if mode == 'fit_only' else (x-gap)/SCALE,
                       0. if mode == 'gap_only' else (y-radius)/SCALE)
                 for x, y, _, _ in history]
    weights = [exp(-.5*d*d) for d in distances]
    labels = [float(b)-(.5 if mode == 'absolute' else float(a)) for _, _, a, b in history]
    if mode == 'rotated':
        n = len(labels)//2
        labels = labels[-n:] + labels[:-n]
    return fsum(w*y for w, y in zip(weights, labels, strict=True))/(1+fsum(weights)), min(distances)


def replay(rows, prior, mode):
    """Finish each launch before adding any paired outcomes from that launch."""
    if mode not in MODES:
        raise ValueError(mode)
    history = [] if mode == 'cold' else list(prior)
    pending = []
    previous = panel = None
    choices = []
    for row in rows:
        if row['id'] != previous:
            if mode == 'reset' and row['panel'] != panel:
                history = list(prior)
            elif mode not in ('ordinary', 'refit', 'frozen', 'prior_risk'):
                history.extend(pending)
            previous, panel, pending = row['id'], row['panel'], []
        use, score, distance = False, None, None
        if row['gap'] > WARNING:
            if mode in ('ordinary', 'refit', 'prior_risk'):
                use = mode == 'refit' or (mode == 'prior_risk' and row['risk_choice'])
            else:
                score, distance = predict(history, row['gap'], row['radius'], mode)
                use = score > 0
            pending.append((row['gap'], row['radius'], *row['legal']))
        choices.append((use, score, distance, len(history)))
    return choices
