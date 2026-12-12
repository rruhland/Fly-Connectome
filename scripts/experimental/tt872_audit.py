"""Rescore complete game streams, both memories, contact coverage and matched changes."""
from collections import Counter
from pathlib import Path
from statistics import mean
from time import sleep
import sys
from . import tt872_fresh_competence as E, tt815_actual_workspace as K
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

Q,J,S = E.Q,E.J,E.S
ROOT = E.ROOT


def receipt(pt,k):
    return J.T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])


def first(g,h):
    for j,(a,b) in enumerate(zip(g['points'],h['points'])):
        assert a['card']==b['card'] and a['shot']==b['shot']
        if a['actions']==b['actions']:
            assert a['events']==b['events'] and a['placements']==b['placements']
            continue
        t = next(k for k,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v)
        k = max(k for k,w in enumerate(a['windows']) if w['t']<=t)
        x,y = a['windows'][k],b['windows'][k]
        offset = t-x['t']
        assert x['t']==y['t'] and x['pre']==y['pre']
        assert x['ticks'][:offset+1]==y['ticks'][:offset+1]
        arrivals = [receipt(pt,k) for pt in (a,b)]
        return dict(i=g['index'],j=j,k=k,offset=offset,arrival=arrivals,matched=arrivals[0]==arrivals[1],
                    legal=[pt['credit'][k]['legal'] for pt in (a,b)],scores=[g['returns'],h['returns']])
    assert g['returns']==h['returns'] and len(g['points'])==len(h['points'])


def audit(role,n,p,follow):
    state = E.initial(p,role)
    m = E.motor(role) if role!='stock' else None
    files,opening,answers,games,changes,errors = [],[],[],[],[],[]
    cpu = 0.
    longest = 0
    counts = Counter()
    for i in range(n):
        if role=='reset':
            state = E.initial(p,role)
        f = E.path(role,i)
        while follow and not f.exists():
            sleep(3)
        z,g = E.load(role,i)
        assert z['start']==state and g['complete'] and not g['donor']
        assert S.match.verify_stream(g,p['deck'],i)==z['returns']
        assert g['points'][-1]['reason']=='arm_fault'
        if role in ('carry','stock'):
            assert not z['donor']
        if role=='stock':
            assert not z['trace'] and z['end'] is None
        else:
            mem = E.memory(role,state)
            clone,trace = E.verify(g,m,mem,not z['donor'])
            assert trace==z['trace'] and clone.state()==z['end']
            if role not in ('carry','stock'):
                change = first(E.load('carry',i)[1],g)
                if change:
                    changes.append(change)
        score = powered = cursor = 0
        incoming = None
        for j,pt in enumerate(g['points']):
            assert pt['reason']!='timeout' and pt['opening_count']==score
            st = Q.R.W.W.native_stats(pt['events'])
            score = Q.R.W.W.validate_record(dict(stats=st),pt,score)['closing']
            longest = max(longest,st['near'])
            offers = Q.rally_outcomes(pt['events'])
            assert sum(o['powered'] for o in offers)==st['answered']
            powered += st['answered']
            if incoming is None and offers:
                incoming = receipt(pt,0)
            for k,o in enumerate(offers):
                assert o['reward']==float(o['legal'])
                counts['paid'] += int(o['legal'])
                counts['faults'] += int(not o['legal'])
                counts['unanswered'] += int(o['legal'] and not o['powered'])
                if role=='stock':
                    continue
                w,v = pt['windows'][k],trace[cursor]
                assert (v['j'],v['k'],v['legal'],v['digest'])==(j,k,o['legal'],digest_json(mem.state()))
                clk = v['clock']
                eligibility = dict(clock=clk)
                if clk:
                    x = w['ticks'][6]['x']
                    assert clk['x']==x and (clk['pred'],clk['use'])==mem.predict(x)
                    y = next((a for b,d in enumerate(w['ticks']) if (a:=J.C.H.target(b,d['x'])) is not None),None)
                    assert clk['target']==y
                    if y is not None:
                        errors.append(abs(clk['pred']-y))
                if not clk or clk['target'] is None:
                    counts['missing'] += 1
                e = pt['credit'][k]['eligibility'] or {}
                counts['slow'] += int(bool(e.get('slow')))
                if role!='prior' and E.W.cue(w['ticks'][0]['x']):
                    r = mem.choose(E.W.key(w['ticks'][0]['x']))
                    assert r['use']==bool((e.get('route') or {}).get('use'))
                    if not z['donor']:
                        assert r==e['route']
                    eligibility['route'] = r
                    counts['wing_cues'] += 1
                    counts['wing'] += int(r['use'])
                    counts['wing_paid'] += int(r['use'] and o['legal'])
                mem.update(eligibility,o['legal'])
                cursor += 1
        assert incoming and score==g['returns'] and cursor==len(z['trace'])
        if role!='stock':
            assert mem.state()==z['end']
        if role=='locked':
            assert state==z['end']
        state = z['end']
        cpu += z['cpu']
        counts['live'] += int(not z['donor'])
        counts['points'] += len(g['points'])
        answers.append(powered)
        files.append(_hash(f))
        games.append(g)
        opening.append(incoming)
    scores = [g['returns'] for g in games]
    assert counts['paid']==sum(scores) and counts['faults']==n
    assert sum(scores)==sum(answers)+counts['unanswered']
    s = dict(E.X.M.stats(scores),end=state and state['n'],lessons=len((state or {}).get('lessons',[])),
        counts=dict(counts),openings=opening,files=files,longest_point=longest,cpu=cpu,
        coverage=Q.exposure(games),replies=Q.replies(scores,answers),mae=mean(errors) if errors else None,
        split=K.split(games),halves=[E.X.M.stats(scores[k:k+n//2]) for k in (0,n//2)])
    if role=='carry':
        s['workspace'] = K.coverage(K.A.calibration(),[r for g in games for r in K.strikes(g)])
        s['geometry'] = J.Q.geometry(games)
    def net(end):
        return sum(int(c['legal'][0])-int(c['legal'][1]) for c in changes if c['matched'] and c['i']<end)
    s.update(changes=changes,net=net(n),first_net=net(n//2))
    print(role,scores,s['median'],s['total'],counts,flush=True)
    return s


def run(role,n,follow):
    p = E.check()
    with E.context(role):
        r = audit(role,n,p,follow)
    if n==E.N:
        _write(ROOT/f'audit-{role}.json',dict(protocol=_hash(E.PLAN),auditor=_hash(Path(__file__)),result=r))


def report():
    E.check()
    s = {}
    for role in E.ROLES:
        z = _read(ROOT/f'audit-{role}.json')
        assert z['protocol']==_hash(E.PLAN) and z['auditor']==_hash(Path(__file__))
        a = s[role] = z['result']
        assert a['files']==[_hash(E.path(role,i)) for i in range(E.N)]
    primary = s['carry']
    for a in s.values():
        assert len(a['scores'])==E.N
        a['different_openings'] = [i for i,(u,v) in enumerate(zip(primary['openings'],a['openings'])) if u!=v]
    cold = s['cold']
    early = all(primary['halves'][0][k]>cold['halves'][0][k] for k in ('median','total'))
    ok = primary['median']>=30 and primary['zeros']<=1
    print(ok,primary['replies']['rate'],primary['split'])
    _write(ROOT/'summary.json',dict(protocol=_hash(E.PLAN),auditor=_hash(Path(__file__)),results=s,
        panel_pass=ok,opponent_target=primary['replies']['rate']>=.99,
        acceleration=early and cold['first_net']>0))


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        run(sys.argv[1],int(sys.argv[2]),'follow' in sys.argv[3:])
