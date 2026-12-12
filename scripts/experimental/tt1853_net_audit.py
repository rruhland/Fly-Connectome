"""Account for matched native turns, later stream changes and placement coverage."""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.setrecursionlimit(4000)

from . import tt1851_net_games as G, tt1852_net_controls as C, tt1185_switch_audit as metrics
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1853_net_audit')
audit, P = G.partner.spin.audit, G.H.G.P


def describe(games):
    inputs = [(i,pt,True) for i,g in enumerate(games) for pt in g['points']]
    coverage = P.summarize(inputs,P.coverage.calibration())
    del coverage['by_request'], coverage['deliveries_by_case']
    strokes, pairs = [], []
    for _,pt,_ in inputs:
        prev = None
        for d in pt['placements']['delivered']:
            e = next(e for e in pt['events'] if e.get('collider')=='rival_racket'
                     and d['far_contact']['time'] < e['time'] < d['near_bounce']['time'])
            state = [e['velocity'],e['spin']]
            if prev:
                strokes.append(state)
                pairs.append([prev,state])
            prev = state
    assert coverage['answered']==len(strokes)
    return dict(scores=[g['returns'] for g in games],coverage=coverage,
                switches=metrics.summarize(metrics.records(games)),spin=audit.stats(strokes),
                consecutive_spin=audit.changes(pairs))


def compare(a,b,diag):
    assert a['start']==b['start'] and a['role']==b['role']
    p,q = a['points'][0],b['points'][0]
    launch = p['card']['id']
    assert p['card']==q['card'] and p['shot']==q['shot']
    row = dict(launch=launch,prior=a['returns'],changed=b['returns'])
    if launch not in diag:
        assert len(a['points'])==len(b['points'])==1 and a['end']==b['end']
        assert all(p[k]==q[k] for k in ('actions','events','placements','windows','credit','reason'))
        return dict(row,unchanged=True)
    d = diag[launch]
    n = d['matched_events']
    assert p['events'][:n]==q['events'][:n] and p['reason']=='opponent_miss'
    assert q['events'][n:n+4]==d['events'] and d['actual_certificate']
    strike,sep,bounce,legal = d['events']
    assert strike['side']==-1 and legal['kind']=='legal_return' and legal['side']==-1
    first = next(i for i,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
    assert first>=strike['step']
    leg = len(p['placements']['delivered'])
    assert p['placements']['delivered']==q['placements']['delivered'][:leg]
    prior,changed = [pt['placements']['requested'] for pt in (p,q)]
    assert prior[:leg]==changed[:leg]
    assert all(prior[leg][k]==changed[leg][k] for k in
               ('time_s','target','observed_ball','observed_incoming','observed_spin','carriage','brush'))
    req = changed[leg]
    assert req['selected_sector']=='net_cord' and req['commit_time_s'] < strike['time']
    reply = q['placements']['delivered'][leg]
    note = req['net_fallback']
    return dict(row,unchanged=False,matched_events=n,unchanged_prior_deliveries=leg,
                first_changed_command_zero_based=first,contact_step=strike['step'],
                commit_s=req['commit_time_s'],contact_s=strike['time'],net_forecast=note['first_post_bounce'],
                target=req['target'],verified=note['verified'],qualified=note['qualified'],
                native_bounce=legal['ball'],native_departure_spin=sep['spin'],
                actual_certificate=d['actual_certificate'],receive_line=reply['receive_line'],
                player_contact=reply['near_contact']['ball'] if reply['near_contact'] else None,
                player_return=reply['near_landed'],terminal=q['events'][-1]['reason'],
                displaced_restarts=[p['card']['id'] for p in a['points'][1:]])


def run():
    ROOT.mkdir(exist_ok=True)
    proof = G.partner.D.ROOT/'summary.json'
    diag = {d['launch']:d for d in _read(proof)['rows']}
    files = [Path(__file__),proof,C.ROOT/'protocol.json',C.ROOT/'switch.json']
    for plan in [C.ROOT/'protocol.json']+[folder/'protocol.json' for *_,folder in G.cases()]:
        assert all(_hash(Path(f))==h for f,h in _read(plan)['pins'].items())
    prior, changed, rows = [], [], []
    for src,role,index,experiment,folder in G.cases():
        replay = folder/'replay.json'
        new = folder/src.name
        files += [src,new,folder/'protocol.json',replay,folder/f'{role}.json']
        a,b = _read(src),_read(new)
        assert _hash(new)==_read(folder/f'{role}.json')['files'][0]
        assert b['protocol']==_hash(folder/'protocol.json') and b['complete']
        assert a['index']==b['index']==index
        for pt,v in zip(b['points'],_read(replay),strict=True):
            assert v['source']==_hash(new) and v['steps']==len(pt['actions'])
            assert G.W.digest_json(pt['events'])==v['events']
        prior.append(a)
        changed.append(b)
        rows.append(compare(a,b,diag))
    control = _read(C.ROOT/'switch.json')
    assert {q['i'] for q in control['points']}==set(range(12))
    out = dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
               rows=rows, prior=describe(prior), changed=describe(changed),
               native_controls=dict(commands=control['steps'],contacts=control['contacts'],
                                    answers=sum(r['stats']['answered'] for r in control['points'])),
               passed=sum(r['unchanged'] for r in rows)==3 and len(rows)==5)
    _write(ROOT/'summary.json',out)
    print(out['passed'],out['native_controls'])


if __name__=='__main__':
    run()
