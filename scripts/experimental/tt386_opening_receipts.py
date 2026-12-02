"""Grade achieved behavior on the exact shared opening inputs from the completed TT386 games."""
import numpy as np

from . import tt386_direct_rehearsal as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def opening(r):
    offers=r['placements']['delivered']
    if not offers:return None
    o=offers[0]; touch=o['near_contact']; depart=None
    if touch:
        depart=next((a for a in r['events'] if a['kind']=='separation' and a.get('collider')=='learner_racket'
                     and a['time']>=touch['time']-1e-8),None)
    return dict(incoming_sha256=r['tt278'][0]['tt381']['actual_arrival_sha256'],
                actual_paid=bool(o['near_landed']),powered_answer=bool(o['near_landed'] and len(offers)>1),
                touch_center=touch['ball'] if touch else None,touch_time=touch['time'] if touch else None,
                departure=depart['velocity'] if depart else None,departure_time=depart['time'] if depart else None,
                paid_location=next((v['landing_xyz'] for v in r['score']['shots'] if v['side']==1),None) if o['near_landed'] else None)


def report():
    t.checked();sources=(t.law.ROOT/'mixed.json.gz',t.ROOT/'mixed.json.gz'); raw=list(map(_read,sources)); book=[]
    if raw[0]['cards']!=raw[1]['cards'] or any(len(d['rows'])!=t.law.N for d in raw):raise ValueError('Not the exact complete pairs')
    for a,b in zip(*(d['rows'] for d in raw),strict=True):
        v=b['tt386'];inputs=v['sensor']
        if (len(inputs)!=len(b['actions']) or v['camera_digest']!=digest_json(inputs)
            or [r[0] for r in inputs]!=list(range(len(inputs))) or np.abs(b['actions']).max(initial=0.)>.80000000001):
            raise ValueError('Native control or input ledger incomplete')
        stock,pupil=opening(a),opening(b)
        if bool(stock)!=bool(pupil) or stock and pupil and stock['incoming_sha256']!=pupil['incoming_sha256']:
            raise ValueError('Cannot call different actually scored openings the same physical input')
        offset=None if not (stock and pupil and stock['touch_center'] and pupil['touch_center']) else \
               float(np.linalg.norm(np.asarray(pupil['touch_center'])-stock['touch_center']))
        book.append(dict(id=a['shot']['id'],actual_stock=stock,actual_pupil=pupil,touch_center_separation_m=offset,
                         own_full_point=[r['score']['learner'] for r in (a,b)],
                         terminal_reason=[next((e.get('reason') for e in reversed(r['events']) if e['kind']=='point'),None) for r in (a,b)]))
    _write(t.ROOT/'opening-receipts.json',dict(sources={str(f):_hash(f) for f in sources},release_rows=book))


if __name__=='__main__':report()
