"""An optical measure available once a visible ball has gone up and back down."""


def lateral(arc):
    if len(arc) < 3:
        return None
    # Pick the widest nearly equal-height baseline. Interpolate on descent
    # where both marks exist and bracket the ascent height.
    candidates = []
    for i, p in enumerate(arc):
        if p['vz'] < .10:
            continue
        for a, b in zip(arc[i:], arc[i+1:]):
            if b['vz'] > -.10:
                continue
            if b['z'] <= p['z'] <= a['z'] and a['z'] > b['z']:
                f = (a['z']-p['z'])/(a['z']-b['z'])
            elif abs(b['z']-p['z']) <= .015:
                f = 1.
            else:
                continue
            dt = a['t']+f*(b['t']-a['t'])-p['t']
            if dt >= .096:
                candidates.append((dt, (a['y']+f*(b['y']-a['y'])-p['y'])/dt))
    return max(candidates)[1] if candidates else None


def observe(samples):
    """Return two optional slopes, without requesting an impact or outcome."""
    arcs = []
    falling = False
    last = None
    for p in samples:
        if not p or last is not None and p['t'] <= last:
            continue
        if arcs and p['t']-last > .115:
            break
        last = p['t']
        if p['vz'] < -.25:
            falling = True
        if falling and p['vz'] > .10:
            if len(arcs) == 2:
                break
            arcs.append([])
            falling = False
        if arcs:
            arcs[-1].append(p)
    return [lateral(a) for a in (arcs+[[], []])[:2]]


def from_trace(row):
    return observe(p for t in row['trace'] for p in t['obs']['samples'])
