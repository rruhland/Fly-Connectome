"""CL1850. Render the three matched encoder-error comparisons from the saved report."""
import argparse
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / 'artifacts/cl1850_ready_posterior'


def render(data):
    """Use a headless canvas. No simulation, display or global style changes."""
    from io import BytesIO
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ink, muted, grid = '#152d42', '#45596b', '#d9e2e9'
    roles = [('erase', 'Unprepared', '#7d8fa2'),
             ('full', 'Ready with history', '#086c69'),
             ('single', 'Current Ready only', '#b45118')]
    panels = [('sim', 'Independent', 'simulated histories'),
              ('original', 'Original', 'bounce recordings'),
              ('varied', 'Varied', 'bounce recordings')]
    columns = [('first', 'First use of A', 'Both Ready methods tie'),
               ('change', 'Switch to B', 'Current Ready alone leads'),
               ('back', 'Return to A', 'Ready with history leads')]
    fig = Figure(figsize=(13, 7.25), dpi=160, facecolor='white')
    canvas = FigureCanvasAgg(fig)

    def label(x, y, text, size=11, color=ink, weight='normal', align='left'):
        fig.text(x, y, text, fontsize=size, family='DejaVu Sans', color=color,
                 weight=weight, ha=align, va='center')

    def rule(y):
        fig.add_artist(Line2D([.032, .968], [y, y], lw=.8, color=grid,
                              transform=fig.transFigure))

    label(.032, .939, 'Memory helps on the return but costs accuracy at the switch', 21, weight='bold')
    label(.032, .879, 'Mean absolute error two reads ahead over the first five predictions, in encoder counts. Lower is better.',
          12.2, muted)
    for x, (_, text, color) in zip((.032, .242, .508), roles, strict=True):
        fig.add_artist(Rectangle((x, .809), .019, .022, color=color, lw=0,
                                 transform=fig.transFigure))
        label(x+.027, .82, text, 11.4, weight='bold')
    label(.968, .82, 'CL1850', 10.5, muted, 'bold', 'right')
    rule(.78)

    lefts = (.221, .48, .739)
    width = .225
    for x, (_, title, detail), color in zip(lefts, columns, (muted, roles[2][2], roles[1][2]), strict=True):
        label(x, .733, title, 14, weight='bold')
        label(x, .688, detail, 10.3, color)
    for i, (key, heading, subhead) in enumerate(panels):
        y = .575 - i*.188
        label(.032, y+.034, heading, 13, weight='bold')
        label(.032, y-.006, subhead, 10.8, muted)
        group = data['stats'][key]
        n = [group[stage]['n'] for stage, _, _ in columns]
        counts = f'n = {n[0]} each' if len(set(n)) == 1 else 'n = ' + ' / '.join(map(str, n))
        label(.032, y-.047, counts, 10.4, muted)
        for x, (stage, _, _) in zip(lefts, columns, strict=True):
            ax = fig.add_axes((x, y-.074, width, .148))
            ax.set(xlim=(0, 3.8), ylim=(-.5, 2.5), yticks=[], xticks=range(4))
            ax.spines[:].set_visible(False)
            ax.tick_params(axis='x', labelsize=9.7, colors=muted, length=0, pad=4, labelbottom=i == 2)
            ax.grid(axis='x', color=grid, linewidth=.7)
            ax.set_axisbelow(True)
            vals = group[stage]['early']
            best = min(vals[data['roles'].index(role)] for role, _, _ in roles)
            for j, (role, _, color) in enumerate(roles):
                value = vals[data['roles'].index(role)]
                ax.barh(2-j, value, height=.60, color=color, linewidth=0)
                ax.text(value+.065, 2-j, f'{value:.3f}', va='center', ha='left', color=ink,
                        fontfamily='DejaVu Sans', fontsize=10.5, weight='bold' if value <= best+1e-10 else 'normal',
                        bbox=dict(facecolor='white', edgecolor='none', pad=.8))
        if i < 2:
            rule(y-.094)
    rule(.073)
    label(.032, .036, 'All motion is simulated. Bounce panels replay recorded movements. Bold values mark the lowest error. Sample sizes count histories.',
          10.4, muted)
    stream = BytesIO()
    canvas.print_png(stream, metadata={'Software': 'CL1850'})
    return stream.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true', help='Create the chart in a copy without comparison.png')
    args = p.parse_args()
    with gzip.open(ROOT / 'results.json.gz') as source:
        image = render(json.load(source))
    target = ROOT / 'comparison.png'
    if args.record:
        with target.open('xb') as out:
            out.write(image)
    elif image != target.read_bytes():
        raise ValueError('Different rendering. Check Matplotlib and font versions.')


if __name__ == '__main__':
    main()
