"""CL1665. Reissue public actions and count complete native games by matched start."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

from . import inertial_release_native as native, inertial_release as policy
from .return_curve_score import read, rapid, movement
from .table_context_score import motion
from .table_context import cpu, scoring

ROOT = policy.ROOT
ROLES = ('original', *policy.MODES)
TRIALS = ROOT/'trials.json.gz'


def digest_json(x):
    return sha256(json.dumps(x, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()).hexdigest()


def reissue(rows, games, limits):
    from . import intercept_games as study
    stride, lo, hi = limits
    memory = {role:policy.Response(role) for role in policy.MODES}
    with study.context():
        template = study.game.player(None, 'carry')
        for n, g in enumerate(rows):
            i, j = divmod(n, 2)
            assert (g['i'], g['mode']) == (i, policy.MODES[j])
            bank = template.player.acquired
            agent = deepcopy(template, memo={id(bank):bank})
            native.forks.restore(agent, games, i)
            player = policy.Player(agent, memory[g['mode']])
            assert np.array_equal(limits, player.limits)
            for point in g['points']:
                player.point()
                ref = np.array(games[i]['points'][0]['obs'][0][3])
                paid = {e['step'] for e in point['events'] if e['kind']=='legal_return' and e['side']==1}
                for t, (obs, u) in enumerate(zip(point['obs'], point['actions'], strict=True)):
                    receipt, x, q, expected = obs
                    assert (t in paid) == receipt
                    assert np.array_equal(expected, ref)
                    cmd = player.step(receipt, x, np.array(q), ref)
                    assert cmd.tolist()+[0.] == u and np.max(abs(cmd)) <= .8
                    ref = np.clip(ref+stride*cmd, lo, hi)
            assert g['requests']==player.requests and g['history']==player.agent.player.memory.n
            assert g['log']==player.log


def judge(g):
    wins = offers = partner = fallback = 0
    assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
    for i, p in enumerate(g['points']):
        assert p['opening_count']==wins
        sides = [e['side'] for e in p['events'] if e['kind']=='legal_return']
        assert sides == [(-1)**k for k in range(len(sides))]
        wins += max(0, sides.count(1)-1)
        assert wins == p['closing_count'] and sides.count(-1) == p['offers']
        offers += p['offers']
        partner += int(p['reason']=='opponent_miss')
        fallback += sum(r.get('selected_index') not in (None, 0) for r in p['placements']['requested'])
        if g.get('proof'):
            proof = g['proof'][i]
            assert digest_json(p['events']) == proof['events']
            assert digest_json(p['placements']) == proof['placements']
            assert proof['count']['closing']==wins
    last = g['points'][-1]
    assert last['terminal']['winner']==-1 and last['offers'] and wins==g['returns']
    return dict(awards=wins, offers=offers, partner_faults=partner, fallback=fallback,
                terminal=last['terminal']['reason'], contact=bool(last['placements']['delivered'][-1]['near_contact']),
                replayed=bool(g.get('proof')))


def full_motion(g):
    """Exclude cross-point resets. Aggregate counts and norms over native intervals."""
    acc = Counter()
    for p in g['points']:
        u = np.array(p['actions'])[:, :5]
        q = np.array([o[2] for o in p['obs']])
        dq = np.diff(q, axis=0)
        stats = motion(u, q)
        acc.update({k:sum(stats[k]) for k in (
            'encoder_turns', 'command_turns', 'command_variation', 'velocity_variation')})
        acc.update(encoder_rapid=sum(rapid(dq)), command_rapid=sum(rapid(u)),
                   speed2=float(np.sum((60*dq)**2)), jerk2=float(np.sum((60**3*np.diff(dq,n=2,axis=0))**2)),
                   ticks=len(dq), jerk_ticks=len(dq)-2)
    return dict(acc)


def summary_motion(rows):
    total = {k:sum(r[k] for r in rows) for k in rows[0]}
    v2 = total.pop('speed2')/(5*total['ticks'])
    j2 = total.pop('jerk2')/(5*total.pop('jerk_ticks'))
    per_s = {k:60*v/total['ticks'] for k,v in total.items() if k!='ticks'}
    return dict(**total, per_second=per_s, speed_rms=v2**.5, jerk_per_speed=(j2/v2)**.5)


def cue(g):
    return g['requests'][1]['tick'] if len(g['requests'])>1 else len(g['points'][0]['obs'])


def shifts(a, b):
    """Compare corresponding arm landings. Landing differences arise after recovery."""
    def locations(p):
        return [e['location'][:2] for e in p['events'] if e['kind']=='legal_return' and e['side']==1][1:]
    return [float(np.linalg.norm(np.subtract(x,y))) for x,y in zip(locations(a),locations(b))]


def timing(g):
    """Compare *after* play. A missing separation provides no evidence of clearance."""
    info = []
    end, ix = 0, 0
    for p in g['points']:
        start = end
        end += len(p['obs'])
        while ix < len(g['requests']) and g['requests'][ix]['tick'] < end:
            request = g['requests'][ix]
            ix += 1
            if 'recovery' not in request:
                continue
            t = request['recovery']-start
            receipt, x, *_ = p['obs'][t]
            assert receipt or x[4]>.85
            nxt = g['requests'][ix]['tick'] if ix<len(g['requests']) else end
            stop = min(nxt,end)-start
            exits = [e['step'] for e in p['events'] if e.get('collider')=='learner_racket'
                     and e['kind']=='separation' and request['tick']-start < e['step'] <= stop]
            info.append(dict(tick=t+start, receipt=receipt, span=stop-t, new_cue=nxt<end,
                             after_exit=t-max(exits) if exits else None))
    plans = g.get('log',[])
    if plans:
        assert [p['tick'] for p in plans]==[h['tick'] for h in info]
    gaps = [h['after_exit'] for h in info if h['after_exit'] is not None]
    return dict(total=len(info), receipt=sum(h['receipt'] for h in info),
                earliest=min(gaps, default=None), unknown=len(info)-len(gaps),
                interrupted=sum(h['new_cue'] and h['span']<r['n'] for h,r in zip(info,plans)),
                truncated=sum(not h['new_cue'] and h['span']<r['n'] for h,r in zip(info,plans)))


def compare(triple):
    first = triple[0]
    base = first['points'][0]
    start, recover = (first['requests'][0][k] for k in ('tick', 'recovery'))
    end = min(map(cue, triple))
    result = {}
    for role, g in zip(ROLES, triple, strict=True):
        p = g['points'][0]
        assert p['card']==base['card'] and p['shot']==base['shot']
        assert p['obs'][:recover+1]==base['obs'][:recover+1]
        assert p['actions'][:recover]==base['actions'][:recover]
        change = scoring.first_difference(p['actions'],base['actions'])
        over = cue(g)
        error = pose = None
        if over < len(p['obs']):
            q = p['obs'][over][2]
            error = float(np.max(abs(np.subtract(q, p['obs'][0][3]))))
            if cue(first)<len(base['obs']):
                pose = float(np.linalg.norm(np.subtract(q,base['obs'][cue(first)][2])))
        same_cue = (over == cue(first) and over < min(len(p['obs']),len(base['obs']))
                    and p['obs'][over][1]==base['obs'][over][1])
        result[role] = dict(**judge(g), change=change, cue=over, pose_shift=pose, error=error,
            timing=timing(g), same_cue=same_cue,
            landing_shifts=shifts(base,p), opening=movement(p,start,end), game=full_motion(g),
            releases=len(g.get('log',[])),
            mixes=sum(min(r['mix'])<1 for r in g.get('log',[])),
            projections=sum(max(r['excursion'])>1.e-10 for r in g.get('log',[])))
    return dict(uid=base['card']['id'], start=start, recovery=recover, end=end, results=result)


def credit(old, new):
    delta = np.subtract(new,old)
    return dict(gained=int(np.maximum(delta,0).sum()), lost=int(np.maximum(-delta,0).sum()),
                kept=int(np.minimum(old,new).sum()), longer=int(sum(delta>0)), shorter=int(sum(delta<0)),
                net=int(delta.sum()), without_best=int(delta.sum()-max(0,delta.max())),
                lost_opening=int(sum(a>0 and b==0 for a,b in zip(old,new,strict=True))))


def score(rows, role):
    data = [r['results'][role] for r in rows]
    awards = [s['awards'] for s in data]
    totals = {k:sum(s[k] for s in data) for k in ('awards','offers','partner_faults','fallback',
                                           'contact','releases','mixes','projections','replayed','same_cue')}
    totals.update(sequence=awards, median=float(np.median(awards)), zeros=awards.count(0),
        at_depth=[sum(a>=d for a in awards) for d in (1,2,3,4,8)],
        endings=Counter(s['terminal'] for s in data))
    totals['timing'] = {k:sum(s['timing'][k] for s in data) for k in
                        ('total','receipt','unknown','interrupted','truncated')}
    totals['timing']['earliest'] = min(s['timing']['earliest'] for s in data
                                     if s['timing']['earliest'] is not None)
    for k in ('error','pose_shift'):
        x = [s[k] for s in data if s[k] is not None]
        totals[k] = dict(n=len(x), median=float(np.median(x)), maximum=max(x))
    totals['arm_landings'] = []
    for index in range(max(len(s['landing_shifts']) for s in data)):
        shifts_at_depth = [s['landing_shifts'][index] for s in data if len(s['landing_shifts'])>index]
        totals['arm_landings'].append(dict(n=len(shifts_at_depth),
            median=float(np.median(shifts_at_depth)), maximum=max(shifts_at_depth),
            over_mm=sum(v>.001 for v in shifts_at_depth)))
    windows = [s['opening'] for s in data]
    totals['opening'] = {k:float(np.mean([np.sum(m[k]) for m in windows]))
                         for k in windows[0] if k!='peak_speed'}
    totals['game'] = summary_motion([s['game'] for s in data])
    return totals


def prediction(rows, stride):
    """Pre-update estimates on the updating arm's own writes. Shadow reset has no reward."""
    carry = policy.Response('updating')
    records = []
    for g in rows:
        if g['mode']!='updating':
            continue
        reset = policy.Response('updating')
        errors, recovery = [], []
        tick = 0
        active = {t for h in g['log'] for t in range(h['tick'],h['tick']+h['n'])}
        for p in g['points']:
            v = np.zeros(5)
            last = None
            for _, _, q, ref in p['obs']:
                if last is not None:
                    gap = (ref-last)/stride
                    truth = (q-last)/stride
                    x = np.stack([gap,v],axis=1)
                    est = [np.sum(m.read()*x,axis=1) for m in (carry,reset)] + [gap]
                    if tick > g['requests'][0]['tick']:
                        errors.append(abs((truth-est)*stride))
                        recovery.append(tick-1 in active)
                    for m in (carry,reset):
                        m.observe(gap,v,truth)
                    v = truth
                last = np.asarray(q)
                tick += 1
        records.append((np.array(errors), np.array(recovery)))
    def summarize(data):
        samples = np.concatenate(data)
        return dict(ticks=len(samples),
            mae=dict(zip(('updating','reset','rigid'),samples.mean((0,2)).tolist(),strict=True)))
    def metrics(panel):
        return dict(all=summarize([e for e,_ in panel]), opening=summarize([e[:12] for e,_ in panel]),
                    recovery=summarize([e[mask] for e,mask in panel]))
    result = dict(initial=metrics(records[:12]))
    if len(records)>12:
        result.update(extension=metrics(records[12:]), pooled=metrics(records))
    return result


def panel(rows):
    summary = {k:score(rows,k) for k in ROLES}
    comparisons = {}
    for control, active in (('original','updating'), ('original','rigid'), ('rigid','updating')):
        comparisons[active+'_vs_'+control] = credit(summary[control]['sequence'],summary[active]['sequence'])
    advance = all(comparisons['updating_vs_'+k]['without_best']>0 and
                  comparisons['updating_vs_'+k]['lost_opening']==0 for k in ('original','rigid'))
    advance &= summary['updating']['opening']['encoder_rapid']<summary['original']['opening']['encoder_rapid']
    return dict(games=len(rows), summary=summary, comparisons=comparisons, advance=advance)


def report(paths):
    assert scoring.digest(ROOT/'PROTOCOL.md')==policy.LOCK
    assert scoring.digest(policy.__file__)==native.MOTOR
    files = [Path(__file__), native.SOURCE, *paths]
    records = [read(p) for p in paths]
    for data in records:
        assert all(scoring.digest(k)==v for k,v in data['pins'].items())
        assert data['limits']==records[0]['limits']
    original = read(native.SOURCE)
    assert all(scoring.digest(k)==v for k,v in original['pins'].items())
    games = original['games']
    raw = [r for data in records for r in data['rows']]
    limits = np.array(records[0]['limits'])
    reissue(raw, games, limits)
    rows = [compare((games[i],raw[2*i],raw[2*i+1])) for i in range(len(raw)//2)]
    panels = dict(initial=panel(rows[:12]))
    if len(rows)>12:
        panels.update(extension=panel(rows[12:]), pooled=panel(rows))
    return dict(panels=panels, rows=rows, unmatched=len(raw)%2,
                prediction=prediction(raw[:2*len(rows)],limits[0]),
                native_cpu=[d['cpu'] for d in records], scoring_cpu=cpu(),
                pins={str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files})


def run():
    sys.setrecursionlimit(6000)
    out = ROOT/'results.json'
    if out.exists():
        raise FileExistsError(out)
    result = report([TRIALS, ROOT/'extension.json.gz'])
    out.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    for name, p in result['panels'].items():
        print(name, [p['summary'][r]['awards'] for r in ROLES], p['comparisons'])
    print(result['prediction'])


if __name__=='__main__':
    run()
