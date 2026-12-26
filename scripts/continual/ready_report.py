"""Create an offline report from local Ready v3 drop files or paired Desk 65 CSVs."""
import argparse
import csv
from html import escape
from itertools import groupby
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import paddle_future as future, desk_landmarks as optics
from .paddle_future import number, arm, response_check


def native(data):
    raw = future.unpack(data)
    if raw is None:
        return [], []
    start = data['active']
    tape = []
    for e in data['exchanges']:
        if e['sampled']<start:
            continue
        def pitch(key):
            a = np.array([number(e[key][j]) for j in range(1,4)])
            if np.max(abs(a))>2*np.pi:
                raise ValueError('Expected angles in radians')
            return a
        if 'issued' not in e:
            tape = []
            break
        ref,u,q = pitch('ref'),pitch('issued'),pitch('q')
        if not tape:
            q0,u0 = q,ref
        elif not np.allclose(previous,ref,atol=1.e-8,rtol=0):
            tape = []
            break
        tape.append((1000*(e['sampled']-start),tuple(np.degrees(u-u0)),tuple(np.degrees(q-q0))))
        previous = u
    sizes, scale, samples = [], None, []
    for s,m in zip(data['samples'],data['marks'],strict=True):
        face,ball,wrist = m
        read,stamp = (round(1000*(s[k]-start),5) for k in ('sampled','stamp'))
        if ball is not None:
            x,y,r = map(number,ball[:3])
            if not 0<=x<640 or not 0<=y<480 or r<=0:
                raise ValueError('Invalid fixed camera ball')
        if read<0:
            if scale is None:
                if face is None or ball is None:
                    sizes.clear()
                else:
                    sizes.append(r)
                    if len(sizes)==5:
                        scale = median(sizes)
            continue
        gap = dx = ratio = None
        if ball is not None and scale:
            ratio = r/scale
            if face is not None:
                gap,dx = (number(face[1])-y)/scale,(x-number(face[0]))/scale
        samples.append((optics.Mark(stamp,read,gap,dx),ball is not None,face is not None,wrist is not None,ratio))
    return tape,samples


def paired(camera,motion):
    tapes = dict(arm.logs.read(motion))
    seen = set()
    for key,rows in groupby(csv.DictReader(camera),lambda r:r['id']):
        if key in seen or not key or key not in tapes:
            raise ValueError('Expected matching, contiguous activation IDs')
        seen.add(key)
        samples = []
        for r in rows:
            def value(k):
                return number(float(r[k])) if r[k] else None
            read,stamp = value('read_ms'),value('frame_ms')
            if read<0:
                continue
            ratio = value('ball_radius_ratio')
            if r['face'] not in ('0','1') or r['wrist'] not in ('0','1'):
                raise ValueError('Expected binary visibility fields')
            samples.append((optics.Mark(stamp,read,value('gap_r'),value('dx_r')),
                            ratio is not None,r['face']=='1',r['wrist']=='1',ratio))
        yield tapes[key],samples


def records(folder):
    if (folder/'optical.csv').exists():
        with (folder/'optical.csv').open(encoding='utf-8-sig') as camera, (folder/'readings.csv').open(encoding='utf-8-sig') as joint:
            yield from paired(camera,joint)
        return
    last = None
    for path in sorted(folder.glob('*.json')):
        data = json.loads(path.read_bytes())
        if data.get('active') is not None:
            start = number(data['active'])
            if last is not None and start<=last:
                raise ValueError('Use timestamp-ordered drops from one clock session')
            last = start
        yield native(data)


def describe(tape,samples,profile):
    prior = json.loads(response_check.PRIOR.read_text())['results']['narrow']
    points = [m for m,*_ in samples]
    if any(m.frame>m.read for m in points) or any(
            b.frame<=a.frame or b.read<a.read for a,b in zip(points,points[1:])):
        raise ValueError('Invalid order of frames or deliveries')
    early = [r for r in samples if r[0].read<=150]
    large = [r[0].read for r in early if r[4] is not None and r[4]>=1.45]
    late = [m.read for m in points if m.read-m.frame>120]
    reads = sorted({m.read for m in points})
    gaps = [b-a for a,b in zip([0.,*reads],reads) if b-a>120]
    result = dict(frames=len(early),enlarged=large,scaled=sum(r[4] is not None for r in early),
                  missing=[sum(not r[j] for r in early) for j in (1,2,3)],late=len(late),longest=max(gaps,default=None),
                  flight=optics.landmarks(points),motion=None,
                  timeline=[(m.read,ball,face,w,ratio) for m,ball,face,w,ratio in samples if m.read<=600])
    if len(tape)<2 or any(not 20<=b[0]-a[0]<=50 for a,b in zip(tape,tape[1:])):
        return result
    if arm.fingerprint(tape) in profile.past:
        raise ValueError('Repeated active readings')
    frozen = arm.grade(arm.Profile().follow(tape,learn=False))
    reset = arm.grade(arm.Profile().follow(tape))
    actual = arm.grade(profile.follow(tape))
    result['motion'] = dict(frozen=frozen['mae'],reset=reset['mae'],online=actual['mae'],opening=response_check.compare(tape,prior,5))
    return result


def trace(rows):
    # Every column is a delivered frame, spaced by receipt time.
    bars = []
    for t,group in groupby(rows,key=lambda item:item[0]):
        batch = list(group)
        for i,(_,ball,face,wrist,ratio) in enumerate(batch):
            width = 6/len(batch)
            for j,visible in enumerate((ball,face,wrist)):
                color = '#008777' if visible else '#d5dce4'
                if j==0 and ratio is not None and ratio>=1.45:
                    color = '#ca600d'
                bars.append(f'<rect x="{t*.48+i*width:.2f}" y="{j*10}" width="{width*.82:.2f}" height="8" rx="2" fill="{color}"/>')
    return '<svg role="img" aria-label="Camera marks during 600 milliseconds" viewBox="0 0 295 29">'+''.join(bars)+'</svg>'


def html(rows,source):
    def metric(value,name):
        return f'<div><strong>{escape(str(value))}</strong><span>{name}</span></div>'
    visible = [r for r in rows if r['scaled']]
    camera = [r for r in rows if r['frames']]
    motions = [r['motion'] for r in rows if r['motion'] and r['motion']['opening'] and
               r['motion']['opening']['state'] in ('different','within sample')]
    def portion(group,fn):
        return f'{sum(bool(fn(r)) for r in group)} / {len(group)}' if group else '—'
    stats = (metric(portion(camera,lambda r:r['missing'][0]),'Early side ball loss')+
             metric(portion(visible,lambda r:r['enlarged']),'Enlarged early ball')+
             metric(portion(motions,lambda m:m['opening']['state']=='different'),'Unusual arm response')+
             metric(portion(rows,lambda r:r['flight']),'Two visible lows'))
    lines = []
    for i,row in enumerate(rows,1):
        f = row['flight']
        m = row['motion']
        size = str(len(row['enlarged']))+'/'+str(row['scaled']) if row['scaled'] else '—'
        opening = m and m['opening']
        axis = opening.get('largest') if opening and opening['state']=='different' else None
        items = [str(i),trace(row['timeline']),str(row['missing'][0])+'/'+str(row['frames']) if row['frames'] else '—',
                 size, f"{f['interval_ms']:.0f}" if f else '—', f"{f['drift_r']:+.2f}" if f else '—',
                 escape(axis or (opening['state'] if opening else '—')),
                 f"{m['frozen']:.3f} / {m['reset']:.3f} / {m['online']:.3f}" if m else '—']
        lines.append('<tr>'+''.join('<td>'+x+'</td>' for x in items)+'</tr>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Ready session review</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1180px;padding:4vw 3vw;background:#f3f6f7;color:#173343;font:16px/1.5 system-ui,sans-serif}}
h1{{font-size:clamp(28px,4vw,44px);margin:4px 0 8px;letter-spacing:-.04em}}h2{{font-size:19px;margin:24px 0 6px}}
b{{color:#006b60}}small{{letter-spacing:.13em;font-weight:700}}p{{max-width:88ch;margin:5px 0 14px}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:24px 0}}
section div,article{{background:white;border:1px solid #dce5e9;border-radius:12px;overflow:auto}}
section div{{padding:15px 20px}}strong{{display:block;font-size:30px;line-height:1.35}}span{{font-size:14px}}
table{{border-spacing:0;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;border-bottom:1px solid #edf0f3;padding:10px 11px}}th{{background:#e5edf0;font-weight:600}}svg{{width:223px;display:block}}
</style><main><small>SO-101 &nbsp; / &nbsp; OFFLINE REVIEW</small><h1>What the arm saw and learned</h1>
<p>{escape(source)} · {len(rows)} records in order. The first three cards count records with available evidence. Missing fields appear as dashes.</p>
<section>{stats}</section><article><table><thead><tr><th>Drop</th><th>Receipts · 0–600 ms</th><th>Ball lost</th><th>Large</th><th>Flight ms</th><th>Drift</th><th>Opening</th><th>Frozen / Reset / Online °</th></tr></thead><tbody>{''.join(lines)}</tbody></table></article>
<h2>Reading the camera traces</h2><p>From top to bottom, the strips show the side ball, paddle and wrist ball. <b>Teal</b> means visible, gray means absent and <b style="color:#ae4c00">orange</b> marks a side radius at least 1.45 times its held value. Empty space between marks shows time between deliveries.</p>
<p>Ball lost and Large count frames received in the first 150 ms. The historical Reactive 8 rebound check rejected marks this large. This comparison alone cannot establish blur, rejection by another controller or a missed bounce. Flight measures the interval between two visible lows. Drift measures rightward displacement in held ball radii.</p>
<h2>Reading the motion comparison</h2><p>Opening compares the first five movement intervals with simulated responses to the same commands. An axis names the largest discrepancy when outside the comparison range. The final column shows mean absolute error predicting the next joint change in degrees. Frozen uses the original model throughout. Reset learns within each drop. Online retains those updates across drops. Lower is better.</p>
<p>Only measured observations enter this review. These readings cannot establish contact, physical vibration, readiness or safety. No hardware connection.</p></main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path,help='New local .html file')
    args = parser.parse_args()
    try:
        profile = arm.Profile()
        rows = [describe(t,s,profile) for t,s in records(args.folder)]
        if not rows or args.output.suffix.lower()!='.html':
            raise ValueError('Use a nonempty session folder and a new .html filename')
        text = html(rows,'Local saved observations')
        with args.output.open('x',encoding='utf-8') as f:
            f.write(text)
        print(f'Wrote {len(rows)} records to {args.output}')
    except (ValueError,TypeError,AttributeError,IndexError,KeyError,OSError,csv.Error,OverflowError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
