"""Explain actual direct motor divergence at exactly shared reached receipts."""
import numpy as np

from . import tt577_atlas_games as G, tt577_joint_atlas as M
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def early(tapes, model):
    for j, ps in enumerate(zip(*(tapes[r]['points'] for r in G.ROLES))):
        a=dict(zip(G.ROLES, ps, strict=True))
        stock=a['tt553']
        first=next((t for t, trip in enumerate(zip(*(q['actions'] for q in ps)))
                    if any(u!=trip[0] for u in trip[1:])),None)
        if first is None:
            if any(p['events']!=stock['events'] or p['actions']!=stock['actions']for p in ps):
                raise ValueError('A physical prefix diverged before any actually issued command')
            continue
        if any(q['card']!=stock['card'] or q['shot']!=stock['shot'] for q in ps):
            raise ValueError('Different released ball')
        official_prefix=lambda p:[v for v in p['events']if v['time']<=first/60.+1.e-9]
        if any(official_prefix(q)!=official_prefix(stock)for q in ps):
            raise ValueError('Different actual referee prefix')
        cues={r:next(w for w in reversed(a[r]['windows']) if w['t']<=first)for r in G.ROLES[1:]}
        x=cues['atlas']['cue'];t=cues['atlas']['t']
        if cues['pooled']['cue']!=x or cues['pooled']['t']!=t:
            raise ValueError('Actual live learned arms disagree about the shared public input')
        z={};h={}
        for r,p in a.items():
            leg=max(k for k,o in enumerate(p['placements']['delivered'])
                    if o['far_contact']is not None and o['far_contact']['step']<=first)
            shot=p['placements']['delivered'][leg];hit=shot['near_contact']
            award=rally_outcomes(p['events'])[leg]
            h[r]=arrival(p['events'],shot)
            outgoing=None if hit is None else next(
                (e['velocity']for e in p['events']if e['kind']=='separation'
                 and e['time']>=hit['time']and e.get('collider')=='learner_racket'),None)
            z[r]=dict(leg=leg,first_issued=p['actions'][first],near_contact=None if hit is None else hit['location'],
                      near_bounce=shot['near_bounce']['location'],legal=award['legal'],
                      powered=award['powered'],vx_vy_vz_after_contact=outgoing,point_terminal=p['reason'],
                      legally_paid_continuation=tapes[r]['returns'])
        d=np.sqrt(np.mean((model['support']-x)**2,axis=1));positive=model['support_positive']
        q=d<=float(model['support_scale'])*1.4
        weights=np.exp(-.5*(d/float(model['support_scale']))**2)*q
        mode,margin=M.route(x,model)
        for r in G.ROLES[1:]:
            z[r]['route']=cues[r]
            if first==t:
                z[r]['proposed_current']=M.predict(model,x,r,mode)[0].tolist()
        return dict(point=j,first_separation=first,shared_cue_clock=t,identical_camera_body_feature=True,
                    preceding_real_commands_sha256=digest_json(stock['actions'][:first]),
                    identical_native_events_before_first_change=True,
                    identical_incoming=all(v==h['tt553']for v in h.values()),
                    chart=int(mode),margin=margin,cue=x,actual=z,
                    role_support=dict(positive_groups=len(set(model['support_groups'][q&positive])),
                        tied_or_negative_groups=len(set(model['support_groups'][q&~positive])),
                        positive_mass=float(sum(weights[positive])),other_mass=float(sum(weights[~positive])),
                        closest_positive_group=int(model['support_groups'][positive][np.argmin(d[positive])]),
                        closest_positive_distance=float(d[positive].min())))
    return None


def run():
    p=G.check();m=M.load()
    z=_read(G.RESULT)
    if z['protocol']!=_hash(G.PLAN):
        raise ValueError('Archive cue proof requires settled paired native sources')
    out=[]
    for stage, panel in z['results'].items():
        for r in panel['rows']:
            i=r['index']
            paths={role: (G.file(stage,i,role)if role!='tt553'or stage=='fresh'
                          else G.Path(p['old'][i]['exact_prior_origin']))for role in G.ROLES}
            y=early({k:_read(f) for k,f in paths.items()},m)
            out.append(dict(stage=stage,id=r['id'],audit=y,sources={k:_hash(f)for k,f in paths.items()}))
    _write(G.ROOT/'shared-first-receive.json',dict(physical_results=_hash(G.RESULT),rows=out))
    for q in out:
        a=q['audit']
        print(q['stage'],q['id'],None if not a else (a['first_separation'],a['identical_incoming'],
              a['chart'],a['role_support'],
              {k:(v['legal'],v['legally_paid_continuation'],v['vx_vy_vz_after_contact'])
               for k,v in a['actual'].items()}))


if __name__=='__main__':
    run()
