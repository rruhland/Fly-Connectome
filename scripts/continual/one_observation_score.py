"""CL360. Verify that the first six games are preserved and measure the aftereffect."""
from pathlib import Path
import numpy as np
from . import one_observation as job,live_warning_score as audit
from .one_observation import ROOT,origin,game,replay,digest,_write
from .live_warning_score import check,_read


def compare(a,b):
    assert len(a)==len(b)==24
    for i,(g,h) in enumerate(zip(a,b,strict=True)):
        assert g['points'][0]['card']==h['points'][0]['card']
        if i>=6:
            continue
        assert g['requests']==h['requests'] and g['returns']==h['returns']
        for p,q in zip(g['points'],h['points'],strict=True):
            for key in ('actions','events','obs','placements','card','shot','opening_count','closing_count'):
                assert p[key]==q[key]
    assert a[5]['history']==19 and b[5]['history']==20
    assert a[5]['requests'][-1]['history']==b[5]['requests'][-1]['history']==19
    assert a[6]['requests'][0]['estimate']==b[5]['requests'][-1]['estimate']
    assert a[6]['requests'][0]['estimate']!=b[6]['requests'][0]['estimate']
    contrast = check.contrast(a,b,False)
    net = len(contrast['saved'])-len(contrast['displaced'])
    def suffix(rows):
        scores = [r['returns'] for r in rows[6:]]
        return dict(total=sum(scores),median=float(np.median(scores)),zeros=scores.count(0),
                    theta=[r['requests'][0]['estimate'] for r in rows[6:]])
    return dict(original=suffix(b),omit=suffix(a),net=net,contrast=contrast,
              supports=net>=6 and contrast['without_best']>0)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__)}
    files.update(Path(k.__file__) for k in (job,origin,game,replay,replay.witness,check,check.audit,
                                     check.earlier,check.audit.timing,check.audit.audit,audit))
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = game.deck_for(files)
    paths = (ROOT/'carry/live-2.json.gz',ROOT/'carry/replay-2.json',origin.ROOT/'carry/live-2.json.gz')
    files.update(paths)
    d,proof,base = map(_read,paths)
    assert d['role']==base['role']=='carry'
    for data in (d,proof,base):
        assert all(digest(k)==v for k,v in data['pins'].items())
    with job.context():
        replay.witness.check(arm,d,deck,ready)
    for g,cases in zip(d['games'],proof['proofs'],strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        for p,c in zip(g['points'],cases,strict=True):
            assert w.digest_json(p['events'])==c['events']
            assert w.digest_json(p['placements'])==c['placements']
            assert c['count']['closing']==p['closing_count']
        assert g['returns']==g['points'][-1]['closing_count']
    result = compare(d['games'],base['games'])
    return dict(**result,stats=check.statistics(d['games']),updates=audit.learning(d['games'],'carry'),
        cpu=d['cpu']+proof['cpu'],pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['supports'],d['net'],d['stats']['scores'])
    for role in ('omit','original'):
        print(role,{k:v for k,v in d[role].items() if k!='theta'})
    print({k:v for k,v in d['contrast'].items() if k!='rows'})
