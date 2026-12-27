"""CL1859. Show perpendicular movement and the paired decisions behind the totals."""
import json
from pathlib import Path

import numpy as np

from . import stroke_update_slide as run

PNG = run.ROOT/'comparison.png'
DETAIL = run.ROOT/'decisions.json'


def rows(data):
    evidence = []
    for row in data:
        def result(name):
            return [int(row['wins'][0][row['index'][p+name]]) for p in ('', 'grid_')]

        decisions = {name: result(name) for name in ('base', 'fixed', 'carry')}
        if decisions['base'] == decisions['carry'] == decisions['fixed']:
            continue
        d = row['details']
        def gap(k):
            return float(1000.*np.linalg.norm(np.add(d['gap'], k)))
        evidence.append(dict(key=row['key'], leg=row['j'], decisions=decisions,
                             updated=gap(d['estimates']['carry']), frozen=gap(d['estimates']['fixed']),
                             later=gap(row['label']) if row['label'] is not None else None))
    return evidence


def draw(parts, decisions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, navy, red, green = '#19354b', '#146491', '#ba4224', '#097961'
    plt.rcParams.update({'text.color': ink, 'font.size': 10, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': '#bbc9ce'})
    fig = plt.figure(figsize=(12, 5.4), facecolor='white')
    fig.text(.055, .91, 'An earlier stroke changed the movement, with no net saves',
             fontsize=19, weight='bold')
    fig.text(.055, .85, 'Matched native follow-ups  •  Assisted camera estimates  •  Only the current return counts',
             color='#496371', fontsize=11)
    left = fig.add_axes([.085, .21, .335, .50])
    left.set_title('Single direction  ·  11 of 65 changed', loc='left', pad=15, weight='bold')
    left.spines[['top', 'right']].set_visible(False)
    left.plot([0, 140], [0, 140], '--', color='#bfc9ce')
    left.set(xlim=(0, 140), ylim=(0, 140), xlabel='Travel toward forecast ball (mm)',
             ylabel='Travel perpendicular to aim (mm)')
    left.grid(color='#e8edef')
    left.set_axisbelow(True)
    for p in parts:
        x, y = 1000.*p['radial'], 1000.*p['cross']
        lost = p['key'] == '624-5-carry' and p['j'] == 1
        left.scatter(x, y, s=62, c=red if lost else navy, edgecolors='white', zorder=3)
        if lost:
            left.annotate('Prior win lost', (x, y), (50, 101), color=red,
                          arrowprops=dict(arrowstyle='-', color=red))
    left.text(76, 16, 'Equal travel', color='#526975')
    left.plot([92, 92], [28, 89], color='#9aaeb9', linewidth=.8)
    right = fig.add_axes([.51, .193, .46, .52])
    right.set_title('Position and drive  ·  39 of 228 changed', loc='left', pad=15, weight='bold')
    right.set(xlim=(0, 6), ylim=(0, 6.7))
    right.axis('off')
    right.text(.0, 6.3, 'Start / leg', weight='bold')
    for i, label in enumerate(('Continuous', 'Rounded')):
        right.text(2.38+2.42*i, 6.3, label, ha='center', weight='bold')
    for i, record in enumerate(decisions):
        y = 5.5-i
        right.text(.0, y, f"{record['key']} / {record['leg']}", va='center')
        d = record['decisions']
        for j in range(2):
            delta = d['carry'][j]-d['base'][j]
            label = {0: 'Both legal' if d['carry'][j] else 'Both failed', 1: 'Saved', -1: 'Lost'}[delta]
            right.text(2.38+2.42*j, y, label, ha='center', va='center',
                       color={0: ink, 1: green, -1: red}[delta], weight='bold' if delta else 'normal')
        right.plot([0., 5.95], [y-.47]*2, color='#e7edef')
    right.text(0., .48, 'Net', weight='bold', va='center')
    for i, v in enumerate(('−1', '−2')):
        right.text(2.38+2.42*i, .48, v, color=red, va='center', ha='center', weight='bold')
    fig.text(.055, .053, 'Left shows predicted blade travel at the original meeting time. Right shows every change in award against the acquired motor.',
             fontsize=10, color='#496371')
    fig.savefig(PNG, dpi=132)
    plt.close(fig)


def main():
    assert not PNG.exists() and not DETAIL.exists()
    summary = json.loads(run.RESULT.read_bytes())
    assert summary['pins'][str(run.OUT)] == run.digest(run.OUT)
    decisions = rows(run.read(run.OUT)['rows'])
    assert len(decisions) == 5
    draw(summary['slip']['cases'], decisions)
    files = {Path(__file__), run.OUT, run.RESULT, PNG}
    with DETAIL.open('x') as f:
        json.dump(dict(rows=decisions, pins=run.pins(files), cpu=run.cpu()), f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
