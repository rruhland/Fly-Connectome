"""Classify useful departure feedback before choosing a new direct learning law."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from . import tt416_optical_departure as optics, tt452_short_model as scopes
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt475_impact_policy');P=ROOT/'departure-census.json'
TT469=Path('artifacts/tt469_defensive_reliability/complete-native.json.gz')
SOURCE=tuple(scopes.SOURCES[:4])+tuple(scopes.ROOT/f'{k}-physical.json.gz' for k in ('practice','held'))


def group(legal,terminal):return 'legal' if legal else terminal.get('reason','not_landed')


def native_census():
    # Diagnostic only, no selection/fit inputs or timing labels from this source.
    a=_read(TT469);marked=Counter();groups=defaultdict(list)
    for x in a['rows']:
        q=x['roles']['tt463']['point'];events=q['events'];D=q['placements']['delivered'];t=q['terminal']
        for i,g in enumerate(D):
            h=g['near_contact'];typ=group(g['near_landed'],t)
            if h is None:continue
            marked[typ]+=1
            end=D[i+1]['far_contact']['time'] if i+1<len(D) else t['time']
            s=next((e for e in events if h['time']<e['time']<=end and e.get('collider')=='learner_racket'),None)
            if s is None:continue
            net=any(e.get('collider')=='net' and s['time']<e['time']<end for e in events)
            groups[typ].append((x['id'],s['velocity'],h['ball'],net))
    d={}
    for k,v in groups.items():
        s=np.asarray([z[1] for z in v]);r=np.asarray([z[2] for z in v]);
        d[k]=dict(touches=marked[k],readable=len(s),releases=len({z[0] for z in v}),p20_50_80=np.quantile(s,[.2,.5,.8],axis=0).tolist(),
                  reverse=int(sum(s[:,1]<0.)),slower_than_2=int(sum(s[:,1]<2.)),upward_below_1=int(sum(s[:,2]<1.)),
                  touched_line_ball=np.median(r,axis=0).tolist(),net_touches=int(sum(z[3] for z in v)))
    return d


def tape_rows():
    seen=set()
    for k,p in enumerate(SOURCE):
        d=_read(p)['rows']
        if k>=4:d=[r['base'] for r in d]
        for row in d:
            if 'baseline' in row:row=row['baseline']
            ident=row.get('id',row.get('shot',{}).get('id'))
            if ident in seen:continue
            seen.add(ident);s=row.get('controls',row.get('public'))
            yield ident,s,row['events'],row['placements']['delivered']


def departure(T,start,end):
    s=[(int(z[0]),z[1][:3] if z[1] is not None else None) for z in T if z[0]%2==0 and start<=z[0]<end]
    return optics.describe(s,start)


def quality(q):
    first,far=q['crossings'];f=None if first is None or far is None else (far[0]-first[0])/60.0
    return [None if far is None else far[2], None if f is None or f<=0. else .40/f,
            None if f is None or f<=0. else (far[2]-first[2])/f,q['observed_forward_m']]


def audit_optics():
    out=[];G=defaultdict(list)
    for ident,T,e,actual in tape_rows():
        f,_,_=scopes.full_labels(e);terminal=next(q for q in reversed(e) if q['kind'] in ('point','timeout','let'))
        assert len(f)==len(actual)
        for j,(t,d) in enumerate(zip(f,actual,strict=True)):
            end=f[j+1] if j+1<len(f) else terminal['time']*60.+1.
            kind=group(d['near_landed'],terminal)
            if d['near_contact'] is None:continue # reporting tag only, never a player input
            cue=next((r for r in T if t<r[0]<end and r[1] is not None and r[1][4]<-1.05 and -.99<r[1][1]<-.74),None)
            if cue is None:
                G[kind].append(None);continue
            A=departure(T,int(cue[0]),end);x=quality(A)
            row=dict(id=ident,leg=j,type=kind,public_cue=[int(cue[0]),cue[1],cue[2],cue[3]],departure=A,
                     optical_far_plane_height=x[0],two_plane_forward_velocity=x[1],
                     two_plane_upward_velocity=x[2],observed_forward_progress=x[3]);out.append(row);G[kind].append(row)
    summary={}
    for kind,z in G.items():
        q=[r for r in z if r is not None];a=dict(touched=len(z),cued=len(q),releases=len({r['id'] for r in q}),
            status=dict(Counter(r['departure']['status'] for r in q)))
        for name in ('optical_far_plane_height','two_plane_forward_velocity','two_plane_upward_velocity','observed_forward_progress'):
            u=[r[name] for r in q if r[name] is not None]
            a[name]=dict(n=len(u),p20_50_80=np.quantile(u,[.2,.5,.8]).tolist() if u else None)
        summary[kind]=a
    return summary,out


def run():
    ROOT.mkdir(exist_ok=True,parents=True);n=native_census();c,r=audit_optics()
    _write(P,dict(sources={str(f):_hash(f) for f in (*SOURCE,TT469)},native_measurements_offline_only=n,
                  measured_public_outgoing=c,public_opportunities=r,
                  caveat='Native contact/outcome type is used to describe the old evidence, never a condition or timing input to the new controller. '
                         'Optical planes are kept masked when unseen. Two-plane velocity is a true measured average over that distance, not separation.') )
    for k in ('legal','own_half','floor','out','long_past_endline'):print(k,n.get(k),c.get(k),flush=True)


if __name__=='__main__':run()
