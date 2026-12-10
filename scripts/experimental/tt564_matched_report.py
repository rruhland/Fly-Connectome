"""Compare canonical native evidence for TT564 without replay or altering the intervention."""
from statistics import median
import numpy as np
from . import tt564_outbound_reserve as T
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

RESULT=T.ROOT/"canonical-matched-results.json"


def flight(point,n):
    v=point["placements"]["delivered"][n]
    t0=v["far_contact"]["time"];t1=v["near_bounce"]["time"]
    e=next(z for z in point["events"] if z.get("collider")=="rival_racket" and z["kind"]=="separation" and t0<=z["time"]<=t1)
    return (v["far_contact"],e,v["near_bounce"])


def delta(a,b):
    if type(a)!=type(b):raise ValueError("Different normalized serialized evidence")
    if isinstance(a,dict):
        if a.keys()!=b.keys():raise ValueError("Different native event kind")
        return max((delta(a[k],b[k])for k in a),default=0.)
    if isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError("Different native field dimension")
        return max((delta(x,y)for x,y in zip(a,b)),default=0.)
    if type(a) in (float,int):return abs(a-b)
    if a!=b:raise ValueError("Different event label")
    return 0.


def effects(base,r,clock):
    return T.effect(base,r,clock)


def report():
    p=T.seal();summary=_read(T.RESULT)
    rows=[]
    for c in p['case_list'][:summary['n']]:
        B={role:_read(T.path(c,role))for role in T.STRATEGIES}
        a=B["zero"];source=T.tape(c);n=c["leg"]
        if a["actions"]!=source["actions"][:len(a["actions"])]:
            raise ValueError("Zero role does not physically match source tape")
        if flight(a,n)!=flight(source,n):
            raise ValueError("Zero reference receipt drifted")
        inherited=source["placements"]["delivered"][n-1]["near_contact"]
        X=[]
        for role in T.STRATEGIES[1:]:
            b=B[role]; onset=min(b['changed']) if b['changed'] else len(b['actions'])
            same=b["placements"]["delivered"][n-1]["near_contact"]==inherited
            old_prefix=[v for v in a['events']if v['time']<=onset/60.+1.e-9]
            new_prefix=[v for v in b['events']if v['time']<=onset/60.+1.e-9]
            prior_retained=bool(same and old_prefix==new_prefix and a["actions"][:onset]==b["actions"][:onset])
            y=flight(a,n);z=flight(b,n);exact=y==z
            error=delta(y,z)
            first_in=effects(a,b,a['first_new_even_inbound'])
            far=effects(a,b,a['last_clock_before_far'])
            active=[effects(a,b,t)for t in b["changed"]]
            active=[v for v in active if v is not None]
            matched=prior_retained and b["changed_only_before_far"] and exact
            X.append(dict(role=role,prior_strike_and_prefix_exact=prior_retained,
                prior_hit_evidence_sha256=digest_json(inherited),actual_incoming_exact=exact,
                incoming_max_field_delta=error,near_numeric_equivalent=bool(error<=1.e-8),
                changes_only_in_outbound_before_far=b['changed_only_before_far'],
                first_outbound_control=onset if b["changed"]else None,
                last_changed_clock=max(b['changed']) if b['changed'] else None,
                until_actual_far_after_last_change_s=(b["actual_far_step"]-max(b['changed']))/60. if b['changed'] else None,
                commands_changed=len(b['changed']),before_far=far,first_optical_inbound=first_in,
                maximum_while_active={k:max(v[k]for v in active) for k in ("face_degrees","center_distance_mm","q_max_rad")}if active else {},
                label=dict(zero=a["official"],treated=b["official"]),strict_matched_payoff=matched))
        rows.append(dict(id=c["id"],leg=c["leg"],width=c["width"],entrant=c["role"],roles=X))
    A=[r for z in rows for r in z["roles"]];V=[r["first_optical_inbound"]for r in A if r["first_optical_inbound"]]
    capable=[z["id"]for z in rows if any(r["strict_matched_payoff"]and r["first_optical_inbound"]and
             (r["first_optical_inbound"]["face_degrees"]>=1.5 or r["first_optical_inbound"]["q_max_rad"]>=.035)for r in z["roles"])]
    d=dict(protocol_sha256=_hash(T.PLAN),initial_native_summary_sha256=_hash(T.RESULT),
       correction="Native point_placements contain tuples in some prior-hit fields, archived JSON stores lists; direct cross-type equality was invalid. Compare after canonical serialization. Does not change any commands, labels, thresholds, or stored outcome. Strict equality and sub-nanometric floating differences retained separately.",
       tests=len(A),prior_exact=sum(r["prior_strike_and_prefix_exact"]for r in A),
       strict_physical_matches=sum(r["strict_matched_payoff"]for r in A),
       physically_same_to_1e_8=sum(r["near_numeric_equivalent"]for r in A),
       early_doses_all_ended_before_far=all(r["changes_only_in_outbound_before_far"]for r in A),
       max_first_inbound_q_rad=max(r["q_max_rad"]for r in V),
       max_first_inbound_face_deg=max(r["face_degrees"]for r in V),
       median_active_angle_max_deg=median(r["maximum_while_active"]["face_degrees"] for r in A if r["maximum_while_active"]),
       survives_initial_authority=capable,advance=len(capable)>=2,rows=rows)
    _write(RESULT,d)
    print("TT564 canonical audit",[(k,d[k])for k in ("prior_exact","strict_physical_matches","max_first_inbound_q_rad","max_first_inbound_face_deg","median_active_angle_max_deg","advance")],flush=True)


if __name__=="__main__":
    report()
