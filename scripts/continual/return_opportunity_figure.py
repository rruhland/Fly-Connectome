"""CL1868. Count prior wins at risk beside each individually recoverable loss."""
from pathlib import Path
from time import process_time

import numpy as np

from .return_opportunity import OUT, ROOT, ROLES
from .return_opportunity_score import durable, read

FIGURE = ROOT/'steering.png'


def matrix(rows):
    lost = [r for r in rows if not r['wins'][0][0]]
    lost.sort(key=lambda r: not r['hits'][0][0])
    grid = np.zeros((8, len(lost)), dtype=int)
    summary = []
    for i, role in enumerate(ROLES[1:]):
        for j, row in enumerate(lost):
            k = row['index'][role]
            grid[i, j] = (0 if not k else 4 if durable(row, role) else
                          3 if all(w[k] for w in row['wins']) else
                          2 if row['wins'][0][k] else 1)
        displaced = sum(r['wins'][0][0] and not r['wins'][0][r['index'][role]] for r in rows)
        summary.append((displaced, int((grid[i] >= 2).sum())))
    return grid, summary, sum(r['hits'][0][0] for r in lost)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    if FIGURE.exists():
        raise FileExistsError(FIGURE)
    rows = read(OUT)['rows']
    grid, summary, contact = matrix(rows)
    palette = ['#f3f5f8', '#cdd7e3', '#e1a239', '#16a59b', '#14394b']
    ink, muted, coral = '#183646', '#465c72', '#c55d4c'
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.65), gridspec_kw={'width_ratios':[1., 1.82]})
    fig.subplots_adjust(left=.16, right=.976, top=.696, bottom=.216, wspace=.11)
    fig.text(.025, .907, 'Steering the return with an early change in blade angle',
             fontsize=19, color=ink, fontweight='bold')
    fig.text(.025, .835, f'{len(rows)} historical follow-ups with rounded targets. '
             f'The original movement won {len(rows)-grid.shape[1]} and lost {grid.shape[1]}. '
             'Each row uses one direction throughout.', color=muted, fontsize=12)
    a.set_title('Prior wins lost      Returns gained', loc='center', pad=16, fontsize=11,
                color=ink, fontweight='bold')
    largest = max(v for pair in summary for v in pair)
    for i, (bad, good) in enumerate(summary):
        a.barh(i, -bad, color=coral, height=.56)
        a.barh(i, good, color=palette[3], height=.56)
        a.text(-bad-1., i, str(bad), va='center', ha='right', color=coral, fontsize=10)
        a.text(good+1., i, str(good), va='center', ha='left', color='#047870', fontsize=10)
    a.axvline(0, color='#668191', lw=.8)
    a.set_xlim(-1.16*largest-3., 1.16*largest+3.)
    a.set_yticks(range(8), [f"{'Arm' if i<4 else 'Wrist'}   {role.split('_')[1]}"
                            for i, role in enumerate(ROLES[1:])], color=ink, fontsize=11)
    a.set_xticks([])
    a.tick_params(length=0)
    b.pcolormesh(np.arange(grid.shape[1]+1)-.5, np.arange(9)-.5, grid,
                 vmin=0, vmax=4, cmap=ListedColormap(palette), edgecolors='white', linewidth=.7)
    b.set_xticks([(contact-1)*.5, (contact+grid.shape[1]-1)*.5],
                 [f'{contact} touches without a legal return', f'{grid.shape[1]-contact} misses without contact'],
                 color=ink, fontsize=11, fontweight='bold')
    b.xaxis.tick_top()
    b.tick_params(pad=15, length=0)
    b.set_yticks([])
    b.axvline(contact-.5, color='white', lw=6)
    for ax in (a, b):
        ax.set_ylim(7.5, -.5)
        ax.axhline(3.5, color='white' if ax is b else '#bbcbd6', lw=5 if ax is b else 1)
        ax.spines[:].set_visible(False)
    legend = ['Unchanged', 'Still lost', 'Nominal gain only', 'All three heights', 'Durable rescue']
    fig.legend(handles=[Patch(color=color, label=label) for color, label in zip(palette, legend)],
               loc='lower center', ncol=5, bbox_to_anchor=(.5, .091), frameon=False, labelcolor=ink, fontsize=10.5)
    fig.text(.5, .049, 'Each column tracks an original loss. Durable rescue requires two original losses at nominal height '
             'and nine wins at each resolution.',
             ha='center', fontsize=10, color=muted)
    fig.savefig(FIGURE, dpi=135, facecolor='white')
    plt.close(fig)
    print(Path(__file__).name, process_time())


if __name__ == '__main__':
    main()
