"""CL1888. Display pre-award decisions and cumulative paired outcomes."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from . import rally_experience as p
from .rally_reuse_screen import read

OUT = p.ROOT/'history.png'
INK = '#17314b'
TEAL = '#00746d'
GOLD = '#ae5519'
MUTED = '#697b8d'


def render(report, rows):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.edgecolor': '#c5d2d8', 'axes.labelcolor': INK,
                         'font.size': 10, 'axes.titlelocation': 'left'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), height_ratios=[1., 1.35], sharex='col')
    fig.subplots_adjust(left=.08, right=.97, top=.76, bottom=.16, hspace=.15, wspace=.17)
    fig.text(.04, .925, 'How quickly did awards reveal a sideways forecast error?',
             fontsize=18, weight='bold')
    fig.text(.04, .87, 'Historical follow-ups in order. The learner chose a correction before receiving each legal or failed return.',
             fontsize=11)
    for j, (panel, streams) in enumerate(report['panels'].items()):
        upper, lower = axes[:, j]
        offered = [r for r in rows if r['panel'] == int(panel)]
        x = np.arange(1, len(offered)+1)
        applied = np.array([1000*r['bias'] for r in offered])
        switch = np.flatnonzero(np.diff(applied)) + 1.5
        for ax in (upper, lower):
            ax.set_xlim(.5, x[-1]+.5)
            ax.axvspan(switch[0], switch[1], color='#eff3f5', zorder=-2)
            ax.grid(axis='y', color='#e1e8ec', lw=.7)
        upper.set_title(f'CL{panel}  ·  {len(x)} offers under ±{abs(int(applied[0]))} mm shifts',
                        weight='bold', pad=10)
        upper.set_ylim(-76, 76)
        upper.set_yticks([-50, 0, 50])
        upper.step(x, applied, color=INK, lw=1.8, linestyle='--', where='mid')
        lower.axhline(0., color=MUTED, lw=.8)
        for name, color, label in [('clean', GOLD, 'Clean'), ('stress', TEAL, 'Shifted')]:
            stream = streams[name]
            idx = 3 if name == 'clean' else 0
            choices = np.array([a['k'] for a in stream['trajectory']])
            if name == 'stress':
                upper.step(x, 1000*p.STATES[choices], where='mid', color=color, lw=1.8)
            y = np.array([r['wins'][0][idx] for r in offered])
            gains = np.cumsum(np.array([a['legal'] for a in stream['trajectory']], int)-y)
            assert gains[-1] == stream['carry_vs']['frozen']['net']
            lower.step(x, gains, where='mid', color=color, lw=2)
            lower.annotate(f'{gains[-1]:+d}', (x[-1], gains[-1]), xytext=(4, 0),
                           textcoords='offset points', color=color, weight='bold', va='center')
        lower.set_xlabel('Follow-up number', labelpad=6)
        lower.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        lower.margins(y=.14)
        lower.set_xticks([1, 20, 40, 60, 80, 100, len(x)])
    axes[0, 0].set_ylabel('Sideways shift (mm)')
    axes[1, 0].set_ylabel('Net legal returns vs frozen')
    fig.legend(handles=[Line2D([], [], lw=2, color=c, label=n, linestyle=s) for c, n, s in (
        (INK, 'Injected error', '--'), (TEAL, 'Learner’s estimate and net returns on shifted cues', '-'),
        (GOLD, 'Net returns on clean cues', '-'))], ncol=3, frameon=False,
        loc='lower center', bbox_to_anchor=(.5, .015))
    return fig


if __name__ == '__main__':
    if OUT.exists():
        raise FileExistsError(OUT)
    figure = render(json.loads(p.REPORT.read_text()), read(p.TRIALS)['rows'])
    figure.savefig(OUT, dpi=140)
