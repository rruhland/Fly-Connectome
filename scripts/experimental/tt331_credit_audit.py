"""Reconstruct the direct readout and check source-prefix and issued-action parity."""
import numpy as np

from . import tt331_scaffold_course as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

OUT=study.ROOT/'source-credit-audit.json'
WITHDRAWAL=study.ROOT/'withdrawal-audit.json'


def bytes_equal(a,b):
    return np.asarray(a,dtype=np.float64).shape==np.asarray(b,dtype=np.float64).shape and (
        np.asarray(a,dtype=np.float64).tobytes()==np.asarray(b,dtype=np.float64).tobytes())


def check_weights(file,groups):
    with np.load(file,allow_pickle=False) as found:
        if any(expected.dtype!=found[k].dtype or expected.tobytes()!=found[k].tobytes() for k,expected in zip(
                ('weights','support','groups'),study.pupil.fit(groups),strict=True)):
            raise ValueError('Acquisition snapshot cannot be reconstructed from archived paid-native observations')
    return _hash(file)


def audit():
    p=study.checked(); acquisition=_read(study.CHECK)
    base=_read(study.origin.tape('frozen'))
    if acquisition['protocol_sha256']!=_hash(study.PLAN):
        raise ValueError('The acquisition ledger is not the sealed training course')
    groups={}; evidence=[]
    for role,h in acquisition['factual_tape'].items():
        if _hash(study.st(role))!=h:
            raise ValueError('Actual teacher tape changed')
        d=study.verify(role,p)
        for c,r in zip(d['cards'],d['rows'],strict=True):
            old=base['rows'][base['cards'].index(c)]
            x=r['tt331']; labels=x['trace']
            changes={u['tick']:u for ep in x['teacher']['episodes'] for u in ep['changed']}
            for packet in labels:
                t=packet['tick']; a=np.asarray(r['actions'][t])
                if not bytes_equal(a,packet['issued']) or not bytes_equal(
                        a[:5]-np.asarray(packet['stock'][:5]),packet['residual']):
                    raise ValueError('Recorded residual is not the difference against the issued current-state command')
                if t in changes:
                    k=changes[t]
                    if (not bytes_equal(packet['stock'][:5],k['stock_u']) or
                            np.max(abs(a[:5]-np.asarray(k['issued'])))>1e-7):
                        raise ValueError('Teacher trace used a different stock/reference state')
            if not all(any(p['tick']==t for p in labels) for t in changes):
                raise ValueError('An actual signed teacher action is absent from public captures')
            first=min(changes) if changes else len(r['actions'])
            def events(r):
                return [e for e in r['events'] if e['time']<=first*study.pupil.DT+1e-9]
            same=(bytes_equal(old['actions'][:first],r['actions'][:first]) and
                  digest_json(events(old))==digest_json(events(r)))
            if not same:
                raise ValueError('Teacher course differs before its first actual intervention')
            ledger=study.episode_ledger(r,labels)
            if digest_json(ledger)!=digest_json(x['resolved']):
                raise ValueError('Credit does not agree with physical paid-and-powered consequence')
            k=c['id'];groups[k]=[v['credit'] for v in ledger if 'credit' in v]
            snap=check_weights(study.ROOT/f'readout-teach-{k}.npz',groups)
            if snap!=x['readout_checkpoint']:
                raise ValueError('Archived learned weights changed')
            evidence.append(dict(id=k,verified_equal_prefix_controls=first,
                                 teacher_actuation_ticks=len(changes),public_packets=len(labels),
                                 physically_earned_episodes=len(groups[k]),readout_sha256=snap))
    last=check_weights(study.BANK,groups)
    if last!=acquisition['readout_sha256']:
        raise ValueError('Wrong authentic terminal direct readout')
    _write(OUT,dict(protocol_sha256=_hash(study.PLAN),acquisition_sha256=_hash(study.CHECK),
                    all_source_prefix_and_weights_exact=True,genuine_groups_and_prefix=evidence,readout_sha256=last))


def withdrawal():
    p=study.checked()
    d=_read(study.RESULT)
    if d['protocol_sha256']!=_hash(study.PLAN) or d['learned_sha256']!=_hash(study.BANK):
        raise ValueError('Wrong frozen direct readout and held assignment')
    with np.load(study.BANK,allow_pickle=False) as z:
        w,s,g=(z[k] for k in ('weights','support','groups'))
    receipted={}
    for role,name in d['tape'].items():
        if _hash(study.st(role))!=name:
            raise ValueError('Held tape changed')
        q=study.verify(role,p)
        rows=[]
        for r in q['rows']:
            x=r['tt331']; flags=[]
            if x['teacher'] is not None or x['readout_checkpoint'] is not None:
                raise ValueError('Teacher or credit write leaked into withdrawal')
            for a in x['trace']:
                t=a['tick']; u=np.asarray(r['actions'][t])
                if not bytes_equal(u,a['issued']) or not bytes_equal(u[:5]-np.asarray(a['stock'][:5]),a['residual']):
                    raise ValueError('Held readout command is not the issued residual')
                ask=a.get('unclipped_residual')
                if ask is None:
                    if not np.all(np.asarray(a['residual'])==0):
                        raise ValueError('Readout moved without a causal permitted packet')
                    continue
                if role=='entry':
                    raise ValueError('The ordinary control issued a learned residual')
                feat=np.asarray(a['features'])
                exact=study.pupil.residual(feat,w,s,g,blind=role=='blind')
                learned=study.pupil.residual(feat,w,s,g,blind=False)
                if not bytes_equal(exact,ask) or abs(np.linalg.norm(exact)-np.linalg.norm(learned))>1.e-12:
                    raise ValueError('Withdrawn or blind output is not the declared matched-dose direct readout')
                flags.append([t,int(a['presearch']),np.linalg.norm(exact),np.linalg.norm(a['residual'])])
            used=[a for a in flags if a[-1]>=study.MIN_DOSE]
            rows.append(dict(release=r['shot']['id'],active_ticks=len(used),charged_presearch_ticks=sum(a[1] for a in used),
                        first_changed_control=used[0][0] if used else None,
                        requested_norm_rms=float(np.sqrt(np.mean([a[2]**2 for a in flags]))) if flags else 0.,
                        realized_norm_rms=float(np.sqrt(np.mean([a[3]**2 for a in flags]))) if flags else 0.))
        receipted[role]=rows
    _write(WITHDRAWAL,dict(protocol_sha256=_hash(study.PLAN),results_sha256=_hash(study.RESULT),
                           deployed_model_teacher_free=True,blind_requested_norm_preserved_on_each_visited_packet=True,
                           physical_held_actions_and_readout_exact=True,rows=receipted))


if __name__=='__main__':
    audit()
    if study.RESULT.exists():
        withdrawal()
