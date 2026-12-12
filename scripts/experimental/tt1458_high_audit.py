"""Verify matched arrivals and grade exposure on both high practice attempts."""
from pathlib import Path

from . import tt1457_high_supply as M
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1458_high_audit')
K = M.K


def census():
    plan = M.ROOT/'checked.json'
    p = _read(plan)
    pins = p['pins']
    assert p['rows']==list(M.assignments())
    assert all(_hash(Path(f))==h for f,h in pins.items())
    files = [Path(__file__),plan,M.D.PLAN]
    early = []
    for i in range(2):
        f = M.D.ROOT/f'prior-{i:02}.json.gz'
        files.append(f)
        g = _read(f)
        assert g['protocol']==_hash(M.D.PLAN) and g['complete']
        M.S.check_game(g)
        for pt in g['points']:
            for k,w in enumerate(pt['windows']):
                assert not any(K.cue(t['x']) for t in w['ticks'])
                if k:
                    d = pt['placements']['delivered'][k]
                    early.append(dict(slot=i,leg=k,line=d['receive_line'],paid=d['near_landed']))
    rows = []
    for r in p['rows']:
        f = M.ROOT/f"slot-{r['i']:02}.json.gz"
        files.append(f)
        z = _read(f)
        assert z['protocol']==_hash(plan)
        k = r['k']
        t = z['trigger']
        m = z['matched']
        assert r['departure'] in z['events']
        old = _read(Path(r['f']))['points'][r['j']]
        cut = r['departure']['step']
        assert z['tape'][:cut]==old['actions'][:cut]
        d = z['placements']['delivered'][k]
        req = z['placements']['requested'][k]
        assert req['target']==M.S.draw(old['card'],k,None)
        assert req['commit_time_s']<d['far_contact']['time']
        assert d['near_bounce']!=old['placements']['delivered'][k]['near_bounce']
        w = z['windows'][k]
        assert t==next((w['t']+i for i,a in enumerate(w['ticks']) if K.cue(a['x'])),None)
        if m:
            assert m['base']['legal']==z['prior']
            assert m['base']['events']==M.T.digest_json(z['events'])
            assert m['fixed']['events']==M.T.digest_json(m['events'])
            assert m['events'][:z['events'].index(d['near_bounce'])+1]==z['events'][:z['events'].index(d['near_bounce'])+1]
        rows.append(dict(slot=r['i'],launch=z['launch'],leg=k,line=d['receive_line'],
            offset=None if t is None else t-w['t'],targeted=req.get('preview',{}).get('extreme',False),
            prior=z['prior'],prior_touch=z['hit'],fixed=m['fixed']['legal'] if m else z['prior'],
            fixed_touch=m['fixed']['hit'] is not None if m else z['hit']))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    active = [r for r in rows if r['offset'] is not None]
    gains = sum(r['fixed'] and not r['prior'] for r in active)
    losses = sum(r['prior'] and not r['fixed'] for r in active)
    return dict(pins=pins,early=early,rows=rows,triggers=len(active),gains=gains,losses=losses,
                passed=len(active)>=4 and gains>=2 and not losses)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = census()
    _write(ROOT/'summary.json',s)
    print(s['triggers'],s['gains'],s['losses'])
