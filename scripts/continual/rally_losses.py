"""CL363. Native evaluation only, never a camera or actor input."""
from collections import Counter
from pathlib import Path
from time import process_time
from . import live_credit as job,unassisted_score as audit,arrival_clock as plane
from .live_credit import digest,_read,_write

ROOT = Path('artifacts/cl363_rally_losses')


def projection(s):
    x = [*s['ball'],*s['velocity']]
    if x[1]<=plane.PLANE or x[4]>=-.85:
        return None,'missing'
    at,_ = plane.flight(x,True)
    wide = abs(at[0])>=.20
    low = at[1]<1. and at[5]<0
    return at.tolist(),('both' if low and wide else 'low' if low else 'wide' if wide else 'other')


def records(g):
    count = 0
    for p in g['points']:
        assert count==p['opening_count']
        events = [e for e in p['events'] if e['kind']=='legal_return' and e['side']==1]
        assert len(events)==1+p['closing_count']-p['opening_count']
        assert p['offers']==len(p['placements']['delivered'])
        count = p['closing_count']
    assert g['complete'] and g['returns']==count and p['reason']=='arm_fault'
    offers = [(p,d) for p in g['points'] for d in p['placements']['delivered']]
    assert len(offers)==count+1
    for j,((p,d),row) in enumerate(zip(offers,audit.breakdown(g),strict=True)):
        assert row['legal']==(j<count)
        sep = audit.audit.separation(p,'table',d['near_bounce'])
        at,band = projection(sep)
        yield dict(start=g['points'][0]['card']['id'],number=j+1,projection=at,band=band,
                   reason=None if row['legal'] else p['terminal']['reason'],**row)


def summarize(rows):
    def group(g):
        losses = [r for r in g if not r['legal']]
        misses = sum(not r['contact'] for r in losses)
        assert not any(r['legal'] and not r['contact'] for r in g)
        return dict(n=len(g),legal=len(g)-len(losses),miss=misses,contact_fault=len(losses)-misses,
                    other_loss=sum(r['band']=='other' for r in losses),
                    bands=dict(Counter(r['band'] for r in g)),reasons=dict(Counter(r['reason'] for r in losses)))
    return dict(all=group(rows),opening=group([r for r in rows if r['number']==1]),
          second_third=group([r for r in rows if 2<=r['number']<=3]),
          fourth_plus=group([r for r in rows if r['number']>=4]),
          later=group([r for r in rows if r['number']>1]),
          later_without_repeat=group([r for r in rows if r['leg']>0 and not r['change']['repeated']]),
          repeated=group([r for r in rows if r['change'].get('repeated')]),
          band={k:group([r for r in rows if r['band']==k]) for k in ('wide','low','both','other','missing')})


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (job,job.game,audit,audit.audit,plane))
    by_player = {}
    deck = None
    for study,folder,roles in (('reference',job.game.ROOT,('center','frozen')),('follow',job.ROOT,job.ROLES)):
        for i,role in enumerate(roles):
            path = folder/role/f'live-{i}.json.gz'
            files.add(path)
            data = _read(path)
            assert all(digest(k)==v for k,v in data['pins'].items())
            cards = [g['points'][0]['card'] for g in data['games']]
            if deck is None:
                deck = cards
            assert len(cards)==24 and cards==deck and data['role']==role
            by_player[study+'_'+role] = [r for g in data['games'] for r in records(g)]
    scores = {name:summarize(rows) for name,rows in by_player.items()}
    for key in ('reference','follow'):
        scores[key] = summarize([r for k,rows in by_player.items() if k.startswith(key+'_') for r in rows])
    return dict(scores=scores,cpu=process_time()-start,rows=by_player,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    print(d['cpu'])
    for key in ('reference','follow'):
        s = d['scores'][key]
        print(key)
        for name,row in list(s.items())[:-1]+list(s['band'].items()):
            print(name,*(row[k] for k in ('n','legal','miss','contact_fault','other_loss')),row['bands'])
