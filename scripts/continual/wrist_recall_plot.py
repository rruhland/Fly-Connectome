"""CL1779. Pair the aggregate comparison with all three setup effects."""
import gzip
import json
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from .wrist_recall_score import ROOT


def effects():
    margin = json.loads(gzip.decompress((ROOT/'margin.json.gz').read_bytes()))['rows']
    values = []
    for g in range(3):
        rows = json.loads((ROOT/f'check-{g}.json').read_bytes())['rows'][4:6]
        tilts, counts = [], []
        for k in ('delete', 'recall'):
            tilts.append(mean(abs(r[k]['calibration']['rest']) for r in rows))
            cases = margin[k][g*6+4:g*6+6]
            assert [r['seed'] for r in cases] == [r['seed'] for r in rows]
            counts.append(np.array([r['release'] for r in cases])[:, :, :, 1])
        difference = counts[1]-counts[0]
        values.append((tilts, int(difference.sum()), difference.sum(0).mean()))
    return values


def plot():
    colors = ['#b54b19', '#08766e']
    ink, gray = '#182e42', '#516478'
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'CL1779', 'font.size': 11,
                         'text.color': ink, 'xtick.color': gray, 'ytick.color': ink})
    fig, (tilt, lift) = plt.subplots(1, 2, figsize=(11.2, 4.35))
    fig.subplots_adjust(left=.101, right=.951, top=.686, bottom=.24, wspace=.31)
    fig.text(.039, .89, 'All three arms leveled better, with little change in total rises',
             size=17, weight='bold')
    fig.text(.04, .802, 'Two drops per arm after restoring the wrist camera and racket. '
             'Each player saw its own images.', color=gray)
    for ax in (tilt, lift):
        ax.spines[:].set_visible(False)
        ax.set_ylim(-.5, 2.5)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dee5ed')
    tilt.set_yticks([2, 1, 0], ['Arm 1', 'Arm 2', 'Arm 3'])
    tilt.set_xticks([0., .3, .6, .9, 1.2])
    tilt.set_xlim(-.025, 1.3)
    tilt.set_title('Mean absolute tilt (°)', loc='left', weight='bold', pad=12)
    lift.set_title('Change in rises per pair of drops', loc='left', weight='bold', pad=12)
    lift.set_yticks([])
    lift.set_xticks([-.3, -.15, 0., .15, .3], ['−.30', '−.15', '0', '+.15', '+.30'])
    lift.set_xlim(-.439, .439)
    lift.axvline(0., color=gray, lw=1)
    for y, (values, count, change) in zip((2, 1, 0), effects(), strict=True):
        tilt.plot(values, [y, y], lw=2.5, color='#bbc8d4')
        for v, color in zip(values, colors, strict=True):
            tilt.scatter(v, y, color=color, s=76, zorder=3, edgecolor='white', lw=.8)
        offset = -.024 if count < 0 else .024
        color = colors[int(count > 0)] if count else gray
        lift.barh(y, change, height=.35, color=color)
        lift.text(change+offset, y, f'{change:+.3f}'.replace('-', '−') if count else '0',
                  va='center', ha='right' if count < 0 else 'left', color=color, weight='bold')
    for x, label, color in zip((.108, .31), ('Delete old lessons', 'Recall'), colors, strict=True):
        fig.text(x, .078, '●  '+label, color=color, weight='bold')
    fig.text(.581, .096, 'Recall minus deletion, averaged over 324 velocity and spin',
             color=gray, size=10)
    fig.text(.581, .047, 'combinations at fixed commands. Actual rises tied 10 to 10.',
             color=gray, size=10)
    path = ROOT/'restoration.svg'
    fig.savefig(path, metadata={'Date': None})
    plt.close(fig)
    path.write_text(''.join(line.rstrip()+'\n' for line in path.read_text().splitlines()))


if __name__ == '__main__':
    plot()
