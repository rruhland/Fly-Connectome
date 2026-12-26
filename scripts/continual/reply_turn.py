"""CL1547. Does a reversal in optical position precede the movement deadline?"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl1547_reply_turn")
SCALE = np.array([.15, .20, .20, .8, 1., 1.])
ROLES = ("carry", "fixed", "cold", "rotated")


def read(samples, early):
    """Yield the first cue only. A missing position breaks a difference."""
    prev = None
    for i, x in enumerate(samples):
        if x is not None:
            fall = prev is not None and prev[1] > .5 and x[1] < prev[1]-.020
            if x[4] < -.85 or (early and fall):
                key = x/SCALE
                if early:
                    change = np.subtract(x[:3], prev[:3]) if fall and x[4] >= -.85 else np.zeros(3)
                    key = np.r_[key, change/.10]
                return i, key
        prev = x
    return None, None


def predict(history, key, rotate=False):
    # CL927 local ridge, repeated here to keep simulator imports out of the reader.
    if key is None or len(history) < 8:
        return np.zeros(5)
    keys, targets = zip(*history)
    delta = np.array(keys)-key
    y = np.roll(targets, len(history)//2, axis=0) if rotate else np.array(targets)
    cost = (delta**2).sum(1)
    idx = np.argsort(cost, kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2, cost[idx[7]]*.5))
    x = np.column_stack((np.ones(len(idx)), delta[idx]))
    gram = x.T@(w[:, None]*x) + np.diag([0.]+[.08]*len(key))
    return np.linalg.solve(gram, x.T@(w[:, None]*y[idx]))[0]


def spare(ref, goal, room, speed):
    """Cycles left after the quickest straight advance to one reference."""
    travel = np.max(np.abs(np.subtract(goal, ref))/speed)
    return room-int(np.ceil(travel-1.e-8))


def latest(case):
    return max(case['times'][k] for k, trial in case['attempts'].items() if all(trial['wins']))


def score(rows):
    strong = [r for r in rows if abs(r['target'][0]) > .01]
    def correct(r, mode, role='carry'):
        return r[mode+'_pred'][role][0]*r['target'][0] > 0
    def metrics(mode, role):
        errors = [np.linalg.norm(np.subtract(r[mode+'_pred'][role], r['target'])) for r in rows]
        return dict(correct=sum(correct(r, mode, role) for r in strong), error=float(np.mean(errors)))
    return dict(n=len(rows), strong=len(strong),
                gain=Counter(r['first']-r['turn'] for r in rows),
                median=float(np.median([r['first']-r['turn'] for r in rows])),
                added=sum(correct(r,'turn') and not correct(r,'first') for r in strong),
                lost=sum(correct(r,'first') and not correct(r,'turn') for r in strong),
                **{m:{role:metrics(m,role) for role in ROLES} for m in ('turn','first')})


def summarize(rows):
    held = [r for r in rows if r['game'] >= 24]
    rescues = [r for r in rows if 'latest' in r]
    assert len(rescues) == 24 and len(held) == 113
    def room(group):
        return {m:{s:sum(r['room'][m][s]>=0 for r in group) for s in ('command','measured')}
                for m in ('recovery','turn','first')}
    wins = [r for r in rows if r['won']]
    assert len(wins) == 224
    gaps = [r['turn']-r['latest'] for r in rescues]
    return dict(later=score(held), wins=score([r for r in held if r['won']]),
                rescue=room(rescues), retained=room(wins),
                stable=sum(g<=0 for g in gaps), late=[min(gaps), float(np.median(gaps)),max(gaps)],
                rescue_gain=Counter(r['first']-r['turn'] for r in rescues))


def deadline(obs, start, turn, stop, goal, speed):
    """Use the original prefix up to each candidate start. No inferred braking."""
    room = np.array([spare(obs[i][3][:5],goal,stop-i,speed)
                     for i in range(start,stop+1)])
    # Original reference increments also obey the cap.
    assert np.all(np.diff(room) <= 0) and room[0] >= 0
    margin = np.subtract(goal,obs[turn][3][:5])
    debt = np.sign(margin)*np.maximum(abs(margin)-(stop-turn)*speed,0.)
    return dict(deadline=int(start+np.flatnonzero(room>=0)[-1]),debt=debt.tolist())


def second_shots(games, trials):
    result = []
    for g, pair in zip(games,sorted(trials,key=lambda t:t['game']),strict=True):
        p = g['points'][-1]
        assert p['card']['id'] == pair['id'] and pair['leg'] == 1
        won = pair['trials'][0]['legal'][0]
        assert won == (g['returns']>1)
        prev,req = g['requests'][:2]
        start = prev['recovery']+4
        packets = [r[1] for r in p['obs'][start:req['tick']+1]]
        first,turn = [read(packets,m)[0] for m in (False,True)]
        result.append(dict(id=pair['id'],won=won,lead=len(packets)-1-turn,gain=first-turn))
    return result


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md'}
    def load(name):
        path = ROOT.parent/name
        files.add(path)
        with (gzip.open(path) if name.endswith('.gz') else path.open('rb')) as stream:
            return json.load(stream)
    bank = ROOT.parent/'cl242_recall_games/motor.npz'
    files.add(bank)
    with np.load(bank) as data:
        step = data['limits'][0,:5]
    speeds = dict(command=.8*step, measured=np.array(load('cl923_reverse_reach/results.json')['cap']))
    targets = {(r['game'],r['leg']): r for r in load('cl1116_time_corridor/results.json')['rows']}
    native = {(r['game'],r['leg']):r for slot in range(4)
              for r in load(f'cl1115_recovery_clock/case-{slot}.json.gz')['rows']}
    histories = {m:([],[]) for m in ('turn','first')}
    rows = []
    for panel, path in enumerate(('cl909_intercept_games/carry/live-3.json.gz',
                                  'cl914_stroke_replication/carry/live-0.json.gz')):
        for i, g in enumerate(load(path)['games']):
            point, = g['points']
            obs = point['obs']
            game = 24*panel+i
            for j, req in enumerate(g['requests'][1:],1):
                recovery = g['requests'][j-1]['recovery']+4
                end = req['tick']
                row = dict(game=game, leg=j, recovery=recovery, cue=end, won=j < len(g['requests'])-1)
                keys = {}
                for m,(practice,current) in histories.items():
                    at, key = read((obs[k][1] for k in range(recovery,end+1)), m == 'turn')
                    row[m] = recovery+at
                    keys[m] = key if row[m]<end else None
                    hist = [practice+current,practice,current,practice+current]
                    row[m+'_pred'] = {r:predict(h,keys[m],r=='rotated').tolist()
                                      for r,h in zip(ROLES,hist)}
                y = np.array(point['actions'][end:end+6])[:,:5].mean(0)*step
                row['target'] = y.tolist()
                for m,k in keys.items():
                    if k is not None:
                        histories[m][panel].append((k,y))
                if (t := targets.get((game,j))):
                    assert t['rescue'] != row['won']
                    stop = row['first'] + t['room']
                    row['room'] = {m:{s:spare(obs[row[m]][3][:5],t['goal'],stop-row[m],speed)
                                      for s,speed in speeds.items()} for m in ('recovery','turn','first')}
                    row['elbow_room'] = {s:float(t['goal'][2]+speed[2]*(stop-row['turn'])
                                                -obs[row['turn']][3][2]) for s,speed in speeds.items()}
                    if t['rescue']:
                        case = native[game,j]
                        assert case['times']['first'] == row['first']
                        row['latest'] = latest(case)
                        row['elbow_need'] = {s:max(0.,row['elbow_room'][s]-2*speed[2]*(stop-row['turn']))
                                             for s,speed in speeds.items()}
                        row.update(deadline(obs,recovery,row['turn'],stop,t['goal'],speeds['command']))
                    assert row['first']-t['at'] >= recovery and obs[row['first']-t['at']][0]
                rows.append(row)
    report = summarize(rows)
    recent = second_shots(load('cl488_fresh_revision/online/live-0.json.gz')['games'],
                          load('cl1543_local_drive_play/trials.json.gz')['rows'])
    report['second'] = recent
    report['elbow_upper'] = {s:min(r['elbow_room'][s] for r in rows if r['won'] and r['game']<24)
                             for s in speeds}
    assert all(r['turn']<=r['first'] for r in rows)
    print(json.dumps(report))
    pins = {str(p.resolve().relative_to(Path.cwd())):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    result = dict(report=report, rows=rows, pins=pins, cpu=process_time()-start)
    with (ROOT/'results.json').open('w') as out:
        json.dump(result,out,separators=(',',':'),allow_nan=False)
    print(result['cpu'])


if __name__ == '__main__':
    main()
