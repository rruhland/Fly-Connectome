"""Compare a saved arm recording with its simulated motion and online forecasts."""
import argparse
from copy import deepcopy
import csv
from html import escape
from io import StringIO
import json
from pathlib import Path
import numpy as np
from . import setup_review as tool
from .cross_axis import STEP

GAIN = Path(__file__).resolve().parents[2]/'artifacts/cl696_desk_response/results.json'
AXES = tool.tool.logs.AXES
MODES = ('carry','frozen','fresh','restart','linear')
NOTICE = 'Offline encoder replay only. These estimates cannot establish safe movement, stopping or release.'


def simulated(commands):
    """Native order CL854, no recurring disturbance, 7 + 25 ms at 30 Hz."""
    gains = np.array(json.loads(GAIN.read_text())['gain'])
    u = np.floor(np.asarray(commands)/STEP+.5)*STEP
    changes = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    age = np.arange(len(u))-.96
    y = np.zeros_like(u)
    for j,row in enumerate(gains):
        impulse = np.interp(age,np.arange(len(row)+1),np.r_[0.,row])
        y[:,j] = np.convolve(changes[:,j],impulse[:min(len(u),10)])[:len(u)]
        # Beyond the last knot every older change has the terminal gain.
        if len(u)>10:
            y[10:,j] += row[-1]*u[:-10,j]
    return np.round(np.floor(y/STEP+.5)*STEP,2)


def fixed(memory,tape):
    # Observe the actual movement. Bypass the learning step in tick by consuming the measurement here.
    frozen = tool.Memory(memory)
    examples = frozen.history
    preds = []
    for _,a,b in tape:
        if frozen.last is not None:
            frozen.dq[:,1:] = frozen.dq[:,:-1].copy()
            frozen.dq[:,0] = np.subtract(b,frozen.last)
            frozen.last = None
        preds.append(frozen.tick(np.asarray(a),np.asarray(b))[1])
    assert frozen.history is examples
    return np.array(preds[:-1])


def turns(q):
    delta = np.diff(q,axis=0)
    prior = np.vstack([np.zeros(3),delta[:-1]])
    return (abs(np.rint(prior/STEP))>=2)&(abs(np.rint(delta/STEP))>=2)&(prior*delta<0)


def attempt(key,tape,carry,fresh,frozen):
    at,u,q = (np.array(x) for x in zip(*tape,strict=True))
    rows = carry.follow(tape)
    p = {k:np.array([r['prediction'] for r in v]) for k,v in
         [('carry',rows),('fresh',fresh.follow(tape)),('restart',tool.Memory().follow(tape))]}
    p.update(frozen=fixed(frozen,tape),linear=np.array([t['linear'] for t in rows]))
    errors = {k:abs(p[k]-np.diff(q,axis=0)) for k in MODES}
    sim = simulated(u)
    mask = turns(q)
    same = turns(sim)&mask&(np.diff(sim,axis=0)*np.diff(q,axis=0)>0)
    events = list(tool.turns.events(key,rows))
    assert int(mask.sum())==sum(e['actual'] for e in events)
    detail = [dict(e,matched=bool(same[e['interval'],AXES.index(e['axis'])])) for e in events if e['actual']]
    return dict(id=key,at=at.tolist(),command=u.tolist(),actual=q.tolist(),sim=sim.tolist(),
                errors={k:v.tolist() for k,v in errors.items()},predicted=(q[:-1]+p['carry']).tolist(),
                held=[r['held'] for r in rows],turns=detail,sim_turns=int(turns(sim).sum()),
                false=sum(e['called'] and not e['actual'] for e in events))


def report(stream,history=0):
    tapes = list(tool.tool.logs.read(stream))
    if not 0<=history<len(tapes):
        raise ValueError('Leave at least one activation for comparison')
    carry,fresh = tool.Memory(),tool.Memory()
    for _,tape in tapes[:history]:
        carry.follow(tape)
    frozen = deepcopy(carry.save())
    rows = [attempt(k,t,carry,fresh,frozen) for k,t in tapes[history:]]
    errors = {k:np.concatenate([r['errors'][k] for r in rows]) for k in MODES}
    angles = np.concatenate([np.abs(np.subtract(r['actual'][1:],r['sim'][1:])) for r in rows])
    mask = np.concatenate([r['held'] for r in rows])
    events = [e for r in rows for e in r['turns']]
    comparisons = {}
    for k in MODES[1:]:
        gains = [float(np.mean(r['errors'][k])-np.mean(r['errors']['carry'])) for r in rows]
        comparisons[k] = dict(wins=sum(g>0 for g in gains),gains=gains,
                              omit=float(np.mean(sorted(gains)[:-1])) if len(gains)>1 else None)
    return dict(notice=NOTICE,history=history,n=len(angles),position=float(angles.mean()),
                comparisons=comparisons,mae={k:float(v.mean()) for k,v in errors.items()},
                held={k:float(v[mask].mean()) if any(mask) else None for k,v in errors.items()},
                axes={k:v.mean(axis=0).tolist() for k,v in errors.items()},
                turns=len(events),coincident=sum(e['matched'] for e in events),
                forecast=sum(e['called'] for e in events),false=sum(r['false'] for r in rows),
                median_ms=float(np.median(np.concatenate([np.diff(r['at']) for r in rows]))),rows=rows)


def chart(r,j):
    times = np.array(r['at'])
    values = {k:np.array(r[k])[:,j] for k in ('actual','sim','command','predicted')}
    floor = np.floor(min(x.min() for x in values.values())*2)/2
    ceil = max(floor+.5,np.ceil(max(x.max() for x in values.values())*2)/2)
    def y(v):
        return 20+122*(ceil-v)/(ceil-floor)
    xs = 68+766*(times/times[-1])
    name = AXES[j]
    parts = [f'<svg role="img" aria-label="{name} joint, degrees over time" viewBox="0 0 870 178">']
    for value in np.linspace(floor,ceil,3):
        parts.append(f'<path class="grid" d="M68 {y(value):.2f}h766"/><text x="58" y="{y(value)+5:.2f}" '
                     f'text-anchor="end">{value:.2f}°</text>')
    for t in np.linspace(0,times[-1],5):
        parts.append(f'<text x="{68+766*t/times[-1]:.1f}" y="168" text-anchor="middle">{t:.0f} ms</text>')
    for k in ('command','sim','actual'):
        points = []
        for i,(x,v) in enumerate(zip(xs,values[k],strict=True)):
            if i and k=='command':
                points.append(f'{x:.2f},{y(values[k][i-1]):.2f}')
            points.append(f'{x:.2f},{y(v):.2f}')
        parts.append(f'<polyline class="{k}" points="{" ".join(points)}"/>')
    for i,v in enumerate(values['predicted'],1):
        parts.append(f'<circle cx="{xs[i]:.2f}" cy="{y(v):.2f}" class="predicted" r="3">'
                     f'<title>{times[i]:.1f} ms · forecast {v:.3f}° · measured {values["actual"][i]:.3f}°</title></circle>')
    for event in r['turns']:
        if event['axis']==name:
            i = event['interval']+1
            parts.append(f'<circle cx="{xs[i]:.2f}" cy="{y(values["actual"][i]):.2f}" class="turn" r="7"/>')
    return ''.join(parts)+'</svg>'


def page(report):
    r = report
    names = dict(carry='Carry and update',frozen='Freeze at split',fresh='Learn from split',
                 restart='Restart each time',linear='Carry linear fit only')
    chunks = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>SO-101 · Recorded arm replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#172f32;font:16px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:28px 16px}h1{font-size:clamp(28px,5vw,44px);letter-spacing:-.045em;margin:6px 0}
h2{font-size:22px;letter-spacing:-.025em}h3{margin-bottom:2px}p{max-width:78ch;margin:10px 0}
small{color:#435e61;font-size:14px}header{border-top:4px solid #136961;padding:20px 0 8px}
section,details{background:white;padding:16px 22px;border:1px solid #d7e2df;border-radius:12px;margin:12px 0}
section h2{margin-top:2px}summary{cursor:pointer;font-weight:650}summary span{font-size:14px;font-weight:450}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}.stats div{flex:1;min-width:162px;border-left:3px solid #18887a;padding-left:14px}
.stats b{display:block;font-size:30px;font-weight:660;letter-spacing:-.04em}
table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:9px 6px;border-bottom:1px solid #dbe5e3}th:first-child,td:first-child{text-align:left}
tbody tr:first-child{background:#e5f5f0}th{font-size:14px}.scroll{overflow:auto}
svg{width:100%;min-width:620px}svg text{font:14px system-ui;fill:#526868}polyline{fill:none;stroke-width:2.7}
.grid{stroke:#dfe7e6}.actual{stroke:#006e65;color:#006e65}.command{stroke:#68767c;stroke-width:1.6;stroke-dasharray:5 4;color:#536066}
.sim{stroke:#93551c;color:#93551c}.turn{stroke:#c93d47;fill:none;stroke-width:2;color:#b52c37}
.predicted{fill:#5f50bc;color:#5f50bc}.key{display:flex;gap:14px;flex-wrap:wrap;font-size:14px;font-weight:650}
@media(max-width:600px){section,details{padding:12px}body{font-size:15px}}
</style><main><header><small>SO-101　 /　 OFFLINE MOTION REVIEW</small><h1>How the arm moved</h1>"""]
    n = len(r['rows'])
    chunks.append(f'<p>{r["history"]} earlier activations · {n} evaluated · {r["n"]} intervals · '
                  f'{r["median_ms"]:.1f} ms median between readings</p></header>')
    stats = [(f'{r["mae"]["carry"]:.4f}°','Mean next-read error'),
             (f'{r["forecast"]} / {r["turns"]}','Abrupt turns predicted'),
             (f'{r["coincident"]} / {r["turns"]}','Turns reproduced in sim')]
    chunks.append('<div class="stats">'+''.join(f'<div><b>{a}</b>{b}</div>' for a,b in stats)+'</div>')
    chunks.append('<section><h2>Did experience help?</h2><p>Each prediction uses the latest encoder reading and '
                  'issued command. Lower absolute error is better. The last column counts activations where '
                  'carrying and updating memory beat that row.</p><div class="scroll"><table><thead><tr>'
                  '<th>Predictor</th><th>All reads</th><th>Held targets</th><th>Carry wins</th></tr></thead><tbody>')
    for k in MODES:
        wins = '—' if k=='carry' else f'{r["comparisons"][k]["wins"]} / {n}'
        held = '—' if r['held'][k] is None else f'{r["held"][k]:.4f}°'
        chunks.append(f'<tr><td>{names[k]}</td><td>{r["mae"][k]:.4f}°</td><td>{held}</td><td>{wins}</td></tr>')
    chunks.append('</tbody></table></div><p><small>All start from the simulated table response. The split is the end '
                  'of the earlier activations. Frozen uses earlier practice without further learning. A restart '
                  'learns within one activation only. The linear fit omits retrieval of similar movements.</small></p></section>')
    chunks.append(f'<section><h2>Where the simulation diverged</h2><p>The nominal simulated position differed from '
                  f'the measured position by {r["position"]:.3f}° on average. This compares complete motions under the '
                  'same commands. The simulator uses a fixed 30 Hz clock, native joint order and no added disturbance. '
                  'Points align by read number on the recorded clock.</p>'
                  f'<p>An abrupt turn means opposite changes of at least two encoder counts on successive reads. '
                  f'The predictor made {r["false"]} false turn calls. A simulation match requires the same interval, '
                  'axis and direction.</p></section><h2>Recorded activations</h2>'
                  '<p>Expand each recording to inspect the three joints. Purple dots predict one reading ahead. '
                  'Each prediction starts at the last measured position. The lines connect samples.</p>')
    for index,row in enumerate(r['rows']):
        e = row['errors']
        chunks.append('<details'+(' open' if not index else '')+'><summary>Activation '+escape(str(row['id']))+
                      f'　<span>Carry {np.mean(e["carry"]):.4f}° · frozen {np.mean(e["frozen"]):.4f}° · '
                      f'restart {np.mean(e["restart"]):.4f}° · {len(row["turns"])} abrupt turns</span></summary>')
        for t in row['turns']:
            chunks.append(f'<p><b>{t["axis"].title()} at {t["at"]:.1f} ms</b> · '
                          +('targets held' if t['held'] else 'target change')+' · '
                          +('predicted' if t['called'] else 'missed by predictor')+' · '
                          +('matched in sim' if t['matched'] else 'absent in sim')+'</p>')
        chunks.append('<p class="key"><span class="actual">━ Measured</span><span class="command">┄ Target</span>'
                      '<span class="sim">━ Simulated</span><span class="predicted">● Forecast</span>'
                      '<span class="turn">◯ Abrupt turn</span></p>')
        for j,axis in enumerate(AXES):
            chunks.append(f'<h3>{axis.title()}</h3><div class="scroll">{chart(row,j)}</div>')
        chunks.append('</details>')
    return ''.join(chunks)+f'<footer><p>{NOTICE} Includes recorded motion data. Keep local.</p></footer></main></html>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('readings',type=Path)
    parser.add_argument('--history',type=int,default=0,help='Earlier complete activations for learning only')
    parser.add_argument('--html',type=Path,help='New local report including recorded movements')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        result = report(StringIO(args.readings.read_text(encoding='utf-8-sig')),args.history)
        payload = json.dumps(result,allow_nan=False)
        if args.html:
            content = page(result)
            with args.html.open('x',encoding='utf-8') as stream:
                stream.write(content)
    except (OSError,KeyError,ValueError,TypeError,OverflowError,csv.Error,np.linalg.LinAlgError) as e:
        parser.error(str(e))
    if args.json:
        print(payload)
        return
    print(NOTICE)
    print(f'{result["history"]} earlier activations, {len(result["rows"])} evaluated, {result["median_ms"]:.1f} ms median read interval.')
    for k,x in result['mae'].items():
        print(f'{k:8} mean absolute next-read error {x:.4f}°')
    print(f'{result["turns"]} abrupt turns, {result["forecast"]} predicted, {result["false"]} false calls, '
          f'{result["coincident"]} reproduced in the nominal simulation.')
    if args.html:
        print(f'Saved local report to {args.html}')


if __name__=='__main__':
    main()
