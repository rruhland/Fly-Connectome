"""Check policy and replay integrity and audit the effects of the two interventions."""
from functools import partial
from pathlib import Path
from unittest.mock import patch
from . import active_recall as experiment,active_switch_score as prior
from .active_recall import ROOT,ROLES,base,replay
from .active_switch_score import _read,_write,digest,audit,opening


def check(role,i,files):
    from scripts.experimental import tt1188_switch_witness as w,tt1065_rotary_transfer as body
    if role in ROLES:
        folder = ROOT/'inverse' if role=='inverse' else ROOT
        n = 2*int(role=='ordinary')+i
    else:
        folder = prior.ROOT
        n = i+2*int(role=='frozen')
    path,proof = folder/f'live-{n}.json.gz',folder/f'replay-{n}.json'
    files.update([path,proof])
    d,j = _read(path),_read(proof)
    for data in (d,j):
        assert all(digest(k)==v for k,v in data['pins'].items())
    deck = _read(prior.source(i))['deck']
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    if role in ROLES:
        assert d['online'] and d['role']==j['role']==role
        with patch.object(base,'Player',partial(experiment.Player,role=role)):
            replay.check(body.Arm(),d,i,deck,ready)
    else:
        assert d['online']==(role=='cumulative')
        replay.check(body.Arm(),d,i,deck,ready)
    for g,cases in zip(d['games'],j['proofs'],strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        for p,c in zip(g['points'],cases,strict=True):
            assert w.digest_json(p['events'])==c['events'] and w.digest_json(p['placements'])==c['placements']
            assert c['count']['closing']==p['closing_count']
        assert g['returns']==g['points'][-1]['closing_count']
    return d['games'],d['cpu']+j['cpu']


def pair(a,b):
    plus,minus = [],[]
    for g,h in zip(a,b,strict=True):
        p,q = g['points'][0],h['points'][0]
        assert p['card']==q['card']
        t = g['requests'][0]['tick']
        assert t==h['requests'][0]['tick']
        assert p['obs'][:t+1]==q['obs'][:t+1]
        if opening(g)!=opening(h):
            (plus if opening(g) else minus).append(p['card']['id'])
    return dict(saved=plus,displaced=minus,delta=sum(g['returns']-h['returns'] for g,h in zip(a,b,strict=True)))


def block(groups,changed=None):
    s = {}
    for role,games in groups.items():
        r = s[role] = audit.summary(games)
        r.pop('passes')
        if role in ROLES and changed is not None:
            req = [v for g in games for v in g['requests']]
            r.update(recognized=sum(v.get('chosen')==changed for v in req),
                     decisions=len(req),first_choices=[g['requests'][0].get('chosen') for g in games])
        if role!='recognize':
            r['comparison'] = pair(groups['recognize'],games)
    return s


def report():
    files = {Path(o.__file__) for o in (experiment,replay,prior,audit,audit.audit,audit.timing)}
    files.update([Path(__file__),Path(__file__).with_name('active_recall_replay.py')])
    groups = {}
    cpu = 0.
    for role in (*ROLES,'frozen','cumulative'):
        games = groups[role] = []
        for i in range(2):
            g,cost = check(role,i,files)
            if role in ROLES:
                cpu += cost
            games.extend(g)
        assert len({g['points'][0]['card']['id'] for g in games})==32
    pooled = block(groups)
    panels = []
    for i in range(2):
        p = {}
        for k,start,end in [('changed',0,8),('normal',8,12),('again',12,16)]:
            p[k] = block({role:g[16*i+start:16*i+end] for role,g in groups.items()},int(k!='normal'))
        panels.append(p)
    def delta(region,role):
        return sum(p[region][role]['comparison']['delta'] for p in panels)
    def balance(region,role):
        c = [p[region][role]['comparison'] for p in panels]
        return sum(len(r['saved'])-len(r['displaced']) for r in c)
    gates = dict(total=all(pooled[k]['comparison']['delta']>0 for k in ('frozen','cumulative','ordinary')),
        initial=all(p['changed']['frozen']['comparison']['delta']>0 for p in panels),
        preserved=sum(len(p['normal']['frozen']['comparison']['displaced']) for p in panels)<=1,
        recall=delta('again','ordinary')>=2)
    return dict(passed=all(gates.values()),criteria=gates,cpu=cpu,pooled=pooled,panels=panels,
        reconstruction=dict(total=pooled['inverse']['comparison']['delta'],ordinary_openings=balance('normal','inverse')),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['cpu'],result['criteria'],result['reconstruction'])
    for k,v in result['pooled'].items():
        print(k,v['total'],v['zeros'],v['median'],v.get('comparison'))
        print([[p[phase][k]['total'] for phase in ('changed','normal','again')] for p in result['panels']])
