"""Plot paired calibration and tolerance results. No simulator dependency."""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1730_readiness_margin')
MODES = [('prior', 'Original', '#405365', 'o'), ('adapt', 'Flight drift', '#007a67', 's'),
         ('grip', 'Camera gravity', '#a45320', '^')]


def data():
    films = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))['rows']
    series = {}
    for k, *_ in MODES:
        path = ROOT.parent/('cl1728_grip_control' if k == 'grip' else 'cl1726_adaptive_level')
        rows = [r for g in range(4) for r in json.loads((path/f'check-{g}.json').read_bytes())['rows']
                if r['level']]
        assert [r['seed'] for r in rows] == [r['seed'] for r in films]
        rest = np.abs([r[k]['calibration']['rest'] for r in rows]).reshape(4, 6)
        n, high = [np.array([r[k][stat] for r in films]) for stat in ('hits', 'high')]
        np.testing.assert_array_equal(n[:, 6], [r[k]['hits'] for r in rows])
        series[k] = rest, n, high
    return series


def draw():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'svg.hashsalt': 'cl1730', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False,
                         'axes.edgecolor': '#ccd4da', 'xtick.color': '#465462',
                         'ytick.color': '#465462', 'text.color': '#142638'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.65))
    fig.subplots_adjust(top=.69, bottom=.20, left=.07, right=.98, wspace=.25)
    results = data()
    for j, (k, name, color, marker) in enumerate(MODES):
        rest, n, high = results[k]
        left.plot(np.arange(1, 7), rest.mean(0), lw=2, color=color, marker=marker,
                  ms=6, label=name)
        values = [(a >= 2).sum() for a in (n[:, 6], high[:, 6], n.min(1), high.min(1))]
        bars = right.bar(np.arange(4)+(j-1)*.255, values, color=color, width=.225)
        right.bar_label(bars, padding=2, fontsize=10, color=color)
    for axis in (left, right):
        axis.tick_params(length=0, pad=7)
        axis.set_axisbelow(True)
        axis.grid(axis='y', color='#e6ebf0')
    for axis, label in ((left, 'Mean absolute tilt at Ready (degrees)'),
                        (right, 'Drops reaching two powered lifts (of 24)')):
        axis.set_title(label, loc='left', weight='bold', fontsize=12, pad=13)
    left.set(ylim=(0, 1.5), yticks=np.arange(0, 1.51, .3),
             xticks=np.arange(1, 7), xlabel='Drop within setup')
    left.axvspan(2.5, 4.5, color='#e9f1fa', zorder=0)
    left.text(3.5, 1.38, 'Actuator changed', color='#415d83', fontsize=9, ha='center')
    right.set(ylim=(0, 15), yticks=(0, 5, 10, 15))
    right.set_xticks(range(4), ['45 mm', '50 mm', '45 mm\nall offsets', '50 mm\nall offsets'])
    fig.text(.055, .915, 'Both learners aligned the paddle. Few extra pairs survived stricter tests.',
             weight='bold', fontsize=16)
    fig.legend(*left.get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(.047, .88),
               ncols=3, frameon=False)
    fig.text(.055, .037, 'Four simulated setups. Offset checks replay the same commands at 13 ball timings from −10 to +10 ms.',
             fontsize=9.5, color='#465462')
    target = ROOT/'alignment.svg'
    fig.savefig(target, metadata={'Date': None})
    target.write_text(''.join(s.rstrip()+'\n' for s in target.read_text().splitlines()))
    plt.close(fig)


if __name__ == '__main__':
    draw()
