"""Only change camera duty on the identical TT176 continuing motor branch."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt155_camera_duty_confirmation as qualification
from . import tt176_continued_rally_skill as standard
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt39_rally_witness import witness
from .tt42_feedback_verification import verify_checkpoint
from .tt111_course_report import summarize, validate

ROOT = standard.ROOT / 'camera-duty'
PLAN, OUT, REPORT, GATE = (ROOT / n for n in ('protocol.json','live.json.gz','comparison.json','gate.json'))
STABLE = standard.ROOT / 'stable.json.gz'
PARENT = standard.SOURCE
PARENT_BANK = PARENT.with_suffix('').with_suffix('.npz')
PHYSICAL = qualification.prior
LEARNER = standard.season.stream.learner
MPC = LEARNER.course.mpc
SELECTED_WITNESS = ROOT / 'record.json'
BASELINE = ROOT / 'stable-first16.json.gz'


class StopBeforeSeventeenth(Exception):
    pass


def seal():
    campaign = _read(standard.PLAN)
    gate = _read(qualification.REPORT)
    q = _read(qualification.OUT)
    pr = _read(standard.ROOT / 'parity.json')
    if (not gate['complete'] or not q['complete'] or len(q['rows']) != 16 or len(gate['blocks']) != 2
            or gate['actual'] != _hash(qualification.OUT)
            or not all(b['conditions']['duty']['learner_returns'] > max(b['assigned_control_returns'].values()) for b in gate['blocks'])):
        raise ValueError('The two independent camera-duty blocks did not beat both controls')
    lengths = {k:max(b['conditions'][k]['maximum'] for b in gate['blocks']) for k in ('ordinary','dense','duty')}
    if lengths['duty'] > max(lengths['ordinary'],lengths['dense']):
        record = _read(qualification.ROOT / 'record.json')
        if (record['source_sha256'] != _hash(qualification.OUT) or record['own'] != lengths['duty']
                or record['clearance']['penetration_samples'] != 0):
            raise ValueError('Need the qualified independent native record')
    if (pr['source'] != _hash(PARENT) or campaign['source'] != _hash(PARENT)
            or campaign['weights'] != _hash(PARENT_BANK)):
        raise ValueError('Different native search replay or starting TT166 motor bank')
    if len(campaign['practice']) != 96 or campaign['controls'] != 16:
        raise ValueError('Different underlying continual assignment')
    sources = (standard.PLAN, PARENT, PARENT_BANK, standard.ROOT/'parity.json', qualification.PLAN,
               qualification.OUT, qualification.REPORT, qualification.ROOT/'record.json',
               Path('scripts/experimental/tt176_continued_rally_skill.py'),
               Path('scripts/experimental/tt139_exact_retina.py'), Path('scripts/experimental/tt139_public_duty.py'),
               Path('scripts/experimental/tt139_held_duty.py'), Path('scripts/experimental/tt75_forward_install.py'),
               Path('scripts/experimental/tt155_camera_duty_confirmation.py'),
               Path(__file__).resolve().relative_to(Path.cwd()))
    spec = dict(schema='tt176-camera-only-corresponding-live-continuation',
                files={str(f):_hash(f) for f in sources if f.exists()}, controls=16,
                first16=campaign['practice'][:16], complete_assignment_sha256=digest_json(campaign['practice']),
                settings=_read(qualification.PLAN)['settings'],
                rule='One actual camera-only branch held to the same centered TT176 EfficientStable actor, first 16 physical starts and live update/checkpoint schedule. Reset only real optical resources per point. The original feature stream to motor priors, reward-write rule, physical actuation limits and body remain unchanged. Exactly the frozen TT139/TT155 outbound pause and shared fixed-wide acquisition affects only engine.observe. No warning-conditioned or early motor intervention. No selected restarts. The full roster is assigned up front for native resume compatibility, but physical game 17 cannot run without qualification.',
                advance='Against the same EfficientStable regular camera first16 only, require strictly higher total actual own returns, no median drop, no drop in games reaching 15, and either more same-arrival rescues than losses or an independently CAD-verified natural point longer than the regular camera matched course maximum. Global record reporting is separately triggered above 72 own. Ordinary immediate and frozen controls, if present, are descriptive context, not this causal comparison.')
    if PLAN.exists() and _read(PLAN) != spec:
        raise ValueError('Cannot change sealed camera branch')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,spec)


def read_plan(feeds=None):
    p = _read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['files'].items()):
        raise ValueError('A sealed camera branch source changed')
    campaign = _read(standard.PLAN)
    if feeds is not None and campaign['feeds'] != _hash(feeds):
        raise ValueError('Changed physical measured launches')
    return p,campaign


def camera_loop(ordinary, counts, limit, settings):
    def play(*pos, **kwargs):
        if counts[0] >= limit:
            raise StopBeforeSeventeenth()
        base_camera = pos[1]
        a = MPC.arena()
        cam, rig, stride, lower, upper = MPC.resources(a)
        shared = PHYSICAL.SameExposureWide(cam,lambda:float(a.data.time))
        wide = PHYSICAL.Wide(shared)
        actor = pos[10]
        session = None
        try:
            if not all(np.array_equal(x,y) for x,y in zip((stride,lower,upper), pos[3:6], strict=True)):
                raise ValueError('Fresh optics altered actuation bounds')
            session = PHYSICAL.duty.Attention(a,rig,shared,settings)
            step = actor.step
            def phase(tick, eye, x, q, ref, base):
                session.public(x)
                return step(tick,eye,x,q,ref,base)
            before = actor.priors
            start = perf_counter()
            with PHYSICAL.forward.attach(actor,session) as audit, patch.object(actor,'step',phase):
                row = ordinary(a,wide,rig,stride,lower,upper,*pos[6:],**kwargs)
            if not (actor.priors is before and actor.step == step):
                raise ValueError('Camera install modified the live motor learner')
            row['forward_observer'] = dict(session.stats(), enabled=True, omitted=session.omitted,
                ordinary_wide_cpu_s=wide.cpu, actor_wide=wide.renders, wide_coalesced=shared.hits,
                decisions=audit['decisions'], public_points=session.points, wall_s=perf_counter()-start)
            counts[0] += 1
            return row
        finally:
            if session is not None:
                session.close()
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()
            if base_camera.renderer._gl_context is not None:
                base_camera.renderer._gl_context.make_current()
    return play


def run(args):
    p, campaign = read_plan(args.feeds)
    prior = _read(OUT) if OUT.exists() else None
    counts = [len(prior['rows']) if prior else 0]
    if args.stage == 'finish':
        evidence = _read(GATE)
        if not evidence['advance'] or evidence['protocol'] != _hash(PLAN) or evidence['stable_sha256'] != _hash(BASELINE):
            raise ValueError('Camera-only promotion gate not met')
        if prior is None or evidence['candidate_prefix'] != digest_json(prior['rows'][:16]):
            raise ValueError('Changed actual camera receipt before continuation')
        maximum = len(campaign['practice'])
    else:
        maximum = p['controls']
    if counts[0] >= maximum:
        return
    args.n = len(campaign['practice'])
    args.mode = 'live'
    args.resume = prior is not None
    try:
        with patch.object(LEARNER.season,'Player',standard.EfficientStable), \
             patch.object(MPC,'play',camera_loop(MPC.play,counts,maximum,p['settings'])):
            LEARNER.evaluate(args,PARENT,standard.PLAN,OUT)
    except StopBeforeSeventeenth:
        if counts[0]!=maximum:
            raise
    d=_read(OUT)
    if len(d['rows'])!=maximum:
        raise ValueError('Physical camera run ended before the assigned boundary')
    check_bank(d)


def check_bank(d):
    old=_read(PARENT)
    with np.load(PARENT_BANK) as f:
        parent_serial=int(f['serial'])
    serial=verify_checkpoint(OUT.with_suffix('').with_suffix('.npz'),
        [None]*parent_serial+d['rows'],d['checkpoint_sha256'])
    r=d['rows']
    if r[0]['memory']['before']!=old['rows'][-1]['memory']['after']:
        raise ValueError('Starting TT166 motor state differs')
    if any(a['memory']['after']!=b['memory']['before'] for a,b in zip(r,r[1:])):
        raise ValueError('Motor experience did not carry across the optics reset')
    return dict(serial, initial_serial=parent_serial, games=len(r))


def comparison():
    p, campaign = read_plan()
    doc=_read(OUT)
    n=p['controls']
    new=doc['rows'][:n]
    if doc['cards']!=campaign['practice'] or len(new)!=n:
        raise ValueError('Await the complete actual first16 reduced-duty branch')
    bank=check_bank(doc)
    baseline=_read(STABLE)
    if baseline['cards']!=campaign['practice'] or len(baseline['rows'])<n:
        raise ValueError('Await the same ordinary RGB stabilized first16')
    baseline=dict(ready=baseline['ready'],cards=baseline['cards'][:n],rows=baseline['rows'][:n])
    if BASELINE.exists() and _read(BASELINE)!=baseline:
        raise ValueError('Ordinary RGB prefix changed after qualification')
    if not BASELINE.exists():
        _write(BASELINE,baseline)
    cases=baseline['cards']
    contrasts=[qualification.compare(y,x,'regular-camera') for x,y in zip(baseline['rows'],new,strict=True)]
    for c,row in zip(doc['cards'],doc['rows']):
        validate(c,row)
        if row['planner'].get('consolidation_started',0)!=int(row['score']['learner']>=3):
            raise ValueError('Expected same fixed motor consolidation clock')
    opened=[q['opening'] for q in contrasts if q['opening']['matched']]
    branch=[q['first_branch_offer'] for q in contrasts if q['first_branch_offer'] and q['first_branch_offer']['same_incoming']]
    new_score,old_score=(summarize(cases,r) for r in (new, baseline['rows']))
    openings=dict(shared=len(opened),rescues=sum(not x['old_paid'] and x['new_paid'] for x in opened),
                  losses=sum(x['old_paid'] and not x['new_paid'] for x in opened))
    shared=dict(offers=len(branch),rescues=sum(not x['landed'][0] and x['landed'][1] for x in branch),
                losses=sum(x['landed'][0] and not x['landed'][1] for x in branch))
    checks=dict(own=new_score['own'] > old_score['own'], median=new_score['median'] >= old_score['median'],
                tail=new_score['at_least_15'] >= old_score['at_least_15'])
    actual_max=max(row['score']['learner'] for row in new)
    control_max=max(row['score']['learner'] for row in baseline['rows'])
    any_long=max(row['score']['learner'] for row in doc['rows'])
    eligible_record=actual_max>control_max and all(checks.values())
    proof=ROOT / 'screen-record.json'
    if eligible_record and not proof.exists():
        ix=next(i for i,r in enumerate(new) if r['score']['learner']==actual_max)
        if new[ix]['events'][-1]['kind']=='point':
            source=ROOT/'screen-record-source.json.gz'
            _write(source,dict(ready=doc['ready'],cards=[doc['cards'][ix]],rows=[new[ix]]))
            with PHYSICAL.school.enabled(cameras=False):
                witness(source,doc['cards'][ix]['id'],proof,False,index=0)
    record = _read(proof) if proof.exists() else None
    if any_long > 72 and (not SELECTED_WITNESS.exists() or _read(SELECTED_WITNESS)['own'] < any_long):
        ix=next(i for i,r in enumerate(doc['rows']) if r['score']['learner']==any_long)
        source=ROOT / f'global-{any_long}-source.json.gz'
        _write(source,dict(ready=doc['ready'],cards=[doc['cards'][ix]],rows=[doc['rows'][ix]]))
        with PHYSICAL.school.enabled(cameras=False):
            witness(source,doc['cards'][ix]['id'],SELECTED_WITNESS,False,index=0)
    checks['shared_or_record']=bool((shared['rescues']>shared['losses']) or (
        record is not None and record['own']==actual_max and eligible_record
        and record['clearance']['penetration_samples']==0))
    hold=dict(protocol=_hash(PLAN),candidate_prefix=digest_json(new),stable_sha256=_hash(BASELINE),checks=checks,advance=all(checks.values()))
    details=qualification.metric(new)
    out=dict(gate=hold,regular_rgb=old_score,camera_duty=new_score,camera_cpu=details,
             camera_completed=len(doc['rows']),initial_bank=bank,shared_first_arrivals=openings,
             shared_first_changed_arrivals=shared,contrasts=contrasts,screen_record=record)
    if not GATE.exists() or len(doc['rows'])<=n:
        _write(GATE,hold)
    elif _read(GATE)!=hold:
        raise ValueError('Initial promotion result changed after continued learning')
    _write(REPORT,out)
    print(hold,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','first16','report','finish'))
    cli.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    cli.set_defaults(deck='practice',cap=240)
    args=cli.parse_args()
    if args.stage=='seal':
        seal()
    elif args.stage=='report':
        comparison()
    else:
        run(args)
