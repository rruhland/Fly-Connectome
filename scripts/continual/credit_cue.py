"""CL153. Reevaluate only the timing of the first public incoming signal."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from .arc_deck import Deck,_read,_write,digest
from . import arc_games as game

ROOT = Path('artifacts/cl153_credit_cue')
RULES = ('original','credit','band','both')


def eligible(role,x,paid):
    if x is None or x[1]>.15 or x[4]>=-.85:
        return False
    if role in ('credit','both') and not paid:
        return False
    return role not in ('band','both') or x[1]>=-.49


def observe(log,award,flight):
    decisions = {}
    for t,x,_,flag in log:
        # Receipts for command t are available starting at command t+1.
        for role in RULES:
            if role not in decisions and eligible(role,x,award is not None and award<t):
                decisions[role] = [t,game.arc.active(flight(x))]
        assert bool(flag)==bool(decisions.get('original',[0,False])[1])
    return decisions


def point(p,flight):
    signals,shots = [],[]
    windows = p['windows']
    contacts = p['placements']['delivered']
    assert len(windows)==len(contacts)
    requests = {r['leg']:r for r in p['placements']['requested']}
    previous = None
    for k,(w,c,entry) in enumerate(zip(windows,p['credit'],contacts,strict=True)):
        if 'outgoing' in w:
            log = w['anticipation']
            cue = observe(log,c['t'] if c['legal'] else None,flight)
            start = far = None
            desired = False
            if k+1<len(windows):
                following = windows[k+1]
                assert c['legal']
                start = following['t']
                desired = game.arc.active(flight(following['ticks'][0]['x']))
                far = 60*contacts[k+1]['far_contact']['time']
                assert far<start
            signals.append(dict(launch=p['card']['id'],k=k,desired=desired,start=start,far=far,cue=cue))
        f = entry['far_contact']['time']
        e = next(e for e in p['events'] if e.get('collider')=='rival_racket' and
                 e['kind']=='separation' and e['time']>=f)
        v = np.array(e['velocity'])
        x,y,z = entry['near_bounce']['ball']
        spin = np.array(e['spin'])
        shot = np.r_[x,-y,np.linalg.norm(v),np.degrees(np.arctan2(v[0],-v[1])),v[2],np.linalg.norm(spin)]
        if k:
            req = requests[entry['leg']]
            diff = np.abs(previous[0]-shot)
            diff[-1] = np.linalg.norm(previous[1]-spin)
            shots.append(dict(launch=p['card']['id'],k=k,paid=c['legal'],values=shot.tolist(),spin=spin.tolist(),
                         change=diff.tolist(),line=entry.get('receive_line') is not None,
                         choice=req['selected_index'],proof=bool((req.get('preview') or {}).get('reach_certificate'))))
        previous = shot,spin
    return signals,shots


def summary(signals,role):
    early,wrong,correct,changed = [],[],[],[]
    lead = []
    read = prem = missed = no_next = 0
    for s in signals:
        key = [s['launch'],s['k']]
        v = s['cue'].get(role)
        if v!=s['cue'].get('original'):
            changed.append(key)
        if not v:
            missed += int(s['start'] is not None)
            continue
        read += 1
        t,trigger = v
        if s['start'] is None:
            no_next += 1
            if trigger:
                early.append(key)
        elif t<=s['far']:
            prem += 1
            if trigger:
                early.append(key)
        elif trigger:
            if s['desired']:
                correct.append(key)
                lead.append(s['start']-t)
            else:
                wrong.append(key)
    return dict(read=read,premature=prem,no_next=no_next,missed=missed,false=wrong,correct=correct,
                early=early,changed=changed,lead=lead)


def panel(k,flight,files):
    deck = Deck(k)
    stamp = deck.root/'results.json'
    report = _read(stamp)
    assert all(digest(f)==v for f,v in report['pins'].items())
    signals,shots = [],[]
    files.add(stamp)
    for s in range(4):
        folder = deck.root/f'case-{s}'/game.ROLE/'direct'
        choices = _read(folder/'choices.json')
        for j in range(4):
            path = folder/f'fixed-{j:02}.json.gz'
            assert digest(path)==report['pins'][str(path)]
            files.add(path)
            g = _read(path)
            uses = []
            for p in g['points']:
                a,b = point(p,flight)
                signals.extend(a)
                shots.extend(b)
                uses.extend(bool(n and game.arc.active(flight(w['ticks'][0]['x']))) for n,w in enumerate(p['windows']))
            assert uses==choices[j]
    totals = report['panels']['prepared']
    assert len(shots)==totals['replies'][0]
    assert sum(s['desired'] for s in signals)==report['checks']['prepared']['high']
    rules = {r:summary(signals,r) for r in RULES}
    old = rules['original']
    for v in rules.values():
        v['ok'] = (not v['early'] and all(x in v['correct'] for x in old['correct'])
                   and len(v['false'])<=len(old['false']))
    def ranges(key):
        return np.percentile([s[key] for s in shots],[0,50,100],axis=0).round(4).tolist()
    return dict(rules=rules,signals=signals,shots=shots,missing=sum(not r['line'] for r in shots),
            later=sum(r['choice']>0 for r in shots),without_proof=sum(not r['proof'] for r in shots),
            values=ranges('values'),change=ranges('change'))


def report():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt1730_approach_history as opt
    files = {Path(__file__),Path(game.__file__),Path(game.arc.__file__),Path(opt.__file__),ROOT/'PROTOCOL.md'}
    panels = [panel(k,opt.flight,files) for k in (0,1)]
    return dict(panels=panels,passed=[r for r in RULES[1:] if all(p['rules'][r]['ok'] for p in panels)],
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    begin = process_time()
    out = report()
    out.update(cpu=process_time()-begin)
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['passed'])
    for p in out['panels']:
        print(p['missing'],p['later'],p['without_proof'],p['values'],p['change'])
        for k,v in p['rules'].items():
            print(k,{j:len(x) if isinstance(x,list) else x for j,x in v.items()})
