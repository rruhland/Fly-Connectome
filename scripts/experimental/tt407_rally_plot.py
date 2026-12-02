"""Show every assigned point alongside where the incoming shots actually went."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .tt407_central_retention import ROOT
from .tt4_transfer_trial import _read


def draw():
    result = _read(ROOT / 'results.json')
    fig, (scores, shots) = plt.subplots(1, 2, figsize=(13, 5.1),
                                        gridspec_kw={'width_ratios': [1.3, 1]}, layout='constrained')
    panels = result['panels']
    initial, learned = (panels[k] for k in ('base', 'corrected'))
    before, after = (np.asarray(p['scores'])[:, 0] for p in (initial, learned))
    x = np.arange(1, len(after) + 1)
    scores.vlines(x, np.minimum(before, after), np.maximum(before, after), color='#a1afb6', linewidth=2.5)
    scores.scatter(x, before, color='white', edgecolor='#485c68', s=40, zorder=3, label='Before coaching')
    scores.scatter(x, after, marker='x', color='#00695c', s=33, zorder=4, label='After coaching')
    scores.set(xlabel='Held game in assigned order', ylabel='Legal SO-101 returns in the full point',
               xticks=[1, 4, 8, 12, 16, 20, 24], ylim=(-.7, max(after.max(), before.max()) + 1))
    scores.set_title('Same 24 starts, teacher off', loc='left', fontweight='bold')
    scores.legend(frameon=False)
    palette = {'paid': '#158069', 'touched_fault': '#c35337', 'untouched': '#283d59'}
    for kind, color in palette.items():
        lines = [r['receive_line']['xyz'] for g in learned['games'] for r in g['tape_receipts']
                 if r['grade'] == kind and r['receive_line']]
        if lines:
            vx, _, vz = np.array(lines).T * 100
            shots.scatter(vx, vz, s=23, alpha=.7, c=color)
    shots.legend(handles=[Line2D([], [], color=c, marker='o', linestyle='', label=s)
                          for c,s in zip(palette.values(), ['Legal return', 'Touched, fault', 'Missed'], strict=True)],
                 frameon=False, fontsize=9)
    shots.set(xlabel='Incoming lateral position (cm)', ylabel='Ball-center height (cm)')
    shots.set_title('Actual central deliveries at y = −1.10 m', loc='left', fontweight='bold')
    for ax in (scores, shots):
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / 'held-games.png', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    draw()
