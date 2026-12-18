"""File-only paired encoder timing check. Prints counts and intervals, no commands."""
import argparse
import json
from pathlib import Path
import numpy as np


def timing(active, stationary, write, earliest):
    """Compare synchronized raw encoder counts at identical times relative to release."""
    if type(write) != int or type(earliest) != int or write >= earliest:
        raise ValueError('Expected a write before earliest plausible impact')
    before, after = [], []
    previous = None
    for a, b in zip(active, stationary, strict=True):
        t = a['ns']
        if (type(t) != int or type(b['ns']) != int or t != b['ns']
                or (previous is not None and t <= previous)):
            raise ValueError('Expected aligned increasing times')
        previous = t
        for row in (a,b):
            if (len(row['counts']) != 5 or any(type(x) != int or not 0 <= x < 4096
                                               for x in row['counts'])):
                raise ValueError('Expected five 12-bit encoder counts')
        delta = (np.subtract(a['counts'], b['counts'])+2048)%4096-2048
        difference = int(abs(delta).max())
        if t <= write:
            before.append(difference)
        elif t < earliest:
            after.append((t, difference))
    if not before:
        raise ValueError('No baseline before issued motion')
    minimum = max(2, 1+max(before))
    first = next((t for t, difference in after if difference >= minimum), None)
    return dict(baseline_samples=len(before), baseline_max=max(before), threshold=minimum,
                available=len(after), detected=first is not None,
                latency_ns=None if first is None else first-write,
                lead_ns=None if first is None else earliest-first)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('trace', type=Path)
    print(json.dumps(timing(**json.loads(cli.parse_args().trace.read_text())), indent=2))
