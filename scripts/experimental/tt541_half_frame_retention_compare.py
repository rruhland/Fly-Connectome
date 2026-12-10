"""Audit first playable receptions across original, learned and true shutter roles."""
from . import tt541_half_frame_retention as G
from .tt4_transfer_trial import _hash, _read, _write


S,T=G.S,G.T
OUT=G.ROOT/'same-roster-comparison.json'


def run():
    p=G.seal();shutter=_read(T.REPORT);ours=_read(G.RESULT)
    if shutter['protocol_sha256']!=_hash(T.PLAN) or ours['retention_plan_sha256']!=_hash(G.PLAN):
        raise ValueError('Different completed old roster')
    rows=[]
    for i,c in enumerate(p['assessment']):
        records={}
        for role,source in [('stock',T.stock(i)),('learned',G.output(i)),('shutter',T.output(i))]:
            d=_read(source);h=_hash(source)
            if not d['complete'] or h != (shutter if role=='shutter' else ours)[
                'files' if role=='shutter' else 'source_hashes'][str(source)]:
                raise ValueError('Missing original complete retained role')
            S.match.verify_stream(d,p,i)
            z=next(r for r in d['points'] if r['offers'])
            q=z['placements']['delivered'][0]
            records[role]=dict(initial_incoming=S.V.T.origin.arrival(z['events'],q),initial_legal=q['near_landed'],
                actual_contact=q['near_contact'],first_playable_point=z['point_index'],
                actual_serve=z['card']['id'],streak=d['returns'])
        if len({r['initial_incoming'] for r in records.values()})!=1:
            raise ValueError('First playable receipt differs physically')
        rows.append(dict(start=c['id'],width=c['exposure'],records=records))
    counts={role:dict(first_playable_paid=sum(r['records'][role]['initial_legal'] for r in rows),
                      scores=[r['records'][role]['streak'] for r in rows])
            for role in ('stock','learned','shutter')}
    diffs={}
    for role in ('learned','shutter'):
        d=[r['records'][role]['streak']-r['records']['stock']['streak'] for r in rows]
        diffs[role]=dict(gains=sum(v>0 for v in d),losses=sum(v<0 for v in d),ties=d.count(0))
    d=dict(sources={str(f):_hash(f) for f in (T.REPORT,G.RESULT)},roles=counts,
           same_first_playable_all_roles=len(rows),paired_gains_losses=diffs, rows=rows)
    _write(OUT,d)
    print([(k,r['first_playable_paid'])for k,r in counts.items()],flush=True)


if __name__=='__main__':
    run()
