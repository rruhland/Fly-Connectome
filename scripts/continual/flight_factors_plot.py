"""Plot the identical release mixtures, one row per installation."""
import gzip
import json

import numpy as np

from .flight_factors import ROOT


def plot():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    mpl.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'cl1743',
                         'font.size': 11, 'text.color': '#19334a', 'axes.labelcolor': '#19334a'})
    data = json.loads(gzip.decompress((ROOT/'common.json.gz').read_bytes()))['data']
    values = {}
    for role in ('prior', 'both'):
        values[role] = [np.concatenate([data[p][role]['stats'][field] for p in ('1736', '1737')])
                        for field in ('later_bias', 'powers')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.9, 6.3), gridspec_kw={'width_ratios': [1.1, 1.]})
    fig.subplots_adjust(left=.16, right=.96, top=.74, bottom=.18, wspace=.18)
    fig.text(.037, .922, 'Only one new setup gained from the combined change', weight='bold', fontsize=19)
    fig.text(.037, .857, 'Each recorded movement faced all 576 velocity and spin pairs from its own panel in simulation.', fontsize=12)
    y = np.arange(8)
    labels = [f'{s}  {n+1}' for s in ('Earlier', 'New') for n in range(4)]
    for axis in [a, b]:
        axis.set_ylim(7.6, -.6)
        axis.set_yticks(y)
        axis.spines[:].set_visible(False)
        axis.grid(axis='x', color='#e3ebef', lw=.9)
        axis.set_axisbelow(True)
        axis.tick_params(axis='both', length=0, pad=8, colors='#35526a')
        axis.axhline(3.5, color='#abbfcf', lw=1)
    dark, orange, purple = '#117768', '#bf4e26', '#47588b'
    a.set_yticklabels(labels)
    b.set_yticklabels([])
    a.set_title('Residual sideways speed, mm/s', loc='left', pad=13, weight='bold', fontsize=12)
    x, z = values['prior'][0], values['both'][0]
    a.set_xlim(-2, 103)
    a.hlines(y, x, z, lw=3, color='#b4c1cc')
    a.scatter(x, y, color=purple, s=49, label='Original', zorder=4)
    a.scatter(z, y, color='white', edgecolors=dark, lw=2, s=54, label='Calibration and timing', zorder=5)
    a.legend(loc='upper left', bbox_to_anchor=(-.02, -.11), ncol=2, frameon=False, handletextpad=.2)
    b.set_title('Change in expected lifts over six drops', loc='left', pad=13, weight='bold', fontsize=12)
    delta = values['both'][1]-values['prior'][1]
    b.set_xlim(-.98, 1.96)
    b.axvline(0, color='#586e7a', lw=1)
    b.xaxis.set_major_locator(MultipleLocator(.5))
    for j, d in enumerate(delta):
        c = dark if d > 0 else orange
        b.barh(j, d, height=.48, color=c)
        b.text(d+np.sign(d)*.045, j, f'{d:+.2f}', color=c, ha='left' if d > 0 else 'right',
               va='center', fontsize=10, weight='bold')
    fig.text(.037, .025, 'Speed is the magnitude of the mean first departure, averaged over drops two to six. Commands and expiry are fixed.',
             fontsize=10, color='#395568')
    target = ROOT/'release_mix.svg'
    fig.savefig(target, metadata={'Date': None})
    plt.close(fig)
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")


if __name__ == '__main__':
    plot()
