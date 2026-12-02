"""Seal and measure a native matched full-table versus TT37-reach pilot."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from . import tt211_open_short_scaffold as prior, tt240_new_stream_retention as roster
from . import tt243_full_table_opponent as full, tt37_opponent as old
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card
from .tt31_ready import centered
from .tt38_joint_mpc import FAR_COMMAND
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt243_full_table')
PLAN = ROOT / 'protocol.json'
SOURCE = prior.LIVE
FEEDS = Path('/workspace/.cache/tt-data/deepmind-54cf18e-rallies.json')
N = 12
CAP = 240
SEED = 243023421
GRID_RELEASE = 12330
GAME_PROFILE = {'reach': old.arena, 'full': full.arena}


def seal(feeds=FEEDS):
    earlier = _read(roster.PLAN)
    ids = list(dict.fromkeys(c['id'] for c in earlier['assessment']))
    if len(ids) != N or set(ids) & set(earlier['excluded']):
        raise ValueError('Release-disjoint roster absent')
    if earlier['feeds'] != _hash(feeds):
        raise ValueError('Changed measured flight recording')
    src = _read(SOURCE)
    if len(src['rows']) != 32 or _hash(prior.weights(SOURCE)) != src['checkpoint_sha256']:
        raise ValueError('Missing actually attained 32-game bank')
    shots = prior.mpc.measured_launches(feeds)
    def fingerprint(i):
        return tuple(v for key, v in sorted(shots[i].items()) if key != 'id')
    fps = [fingerprint(i) for i in ids]
    if len(set(fps)) != N or set(fps) & {fingerprint(i) for i in earlier['excluded']}:
        raise ValueError('Duplicate physical held release')
    rng = np.random.default_rng(SEED)
    existing_seeds = {c[key] for c in earlier['assessment'] + _read(prior.PLAN)['practice']
                      for key in ('seed', 'reply_seed')}
    def seed():
        while (chosen := int(rng.integers(1, 2**30))) in existing_seeds:
            continue
        existing_seeds.add(chosen)
        return chosen
    held = [dict(card(i, 'full', j, seed()), reply_seed=seed(), profile='reach', opening='random')
            for j, i in enumerate(ids)]
    # One fixed centered point in each destination cell. The final 12 stationary
    # probes are literal margins, kept separate from the regular grid.
    grid = [[float(x), float(y), 4., .60]
            for y in (full.DEPTH_EDGES[:-1] + full.DEPTH_EDGES[1:]) / 2
            for x in (full.WIDTH_EDGES[:-1] + full.WIDTH_EDGES[1:]) / 2]
    rim = [[x, y, 4., .60] for y in (-1.365, -.99, -.53, -.025) for x in (-.7575, 0., .7575)]
    diagnostic = [dict(card(GRID_RELEASE, 'full', j, seed()), reply_seed=seed(), diagnostic_target=target,
                       diagnostic='center-grid' if j < len(grid) else 'margin')
                  for j, target in enumerate(grid + rim)]
    design = dict(schema=full.PROFILE, assessment=held, diagnostic=diagnostic,
                  inputs={str(f): _hash(f) for f in
                          (SOURCE, prior.weights(SOURCE), roster.PLAN, prior.mpc.BANK, prior.course.OPTIC,
                           prior.course.PRACTICE, prior.season.fresh.RISK)},
                  feeds=_hash(feeds), seed=SEED, ready=src['ready'], cap=CAP, opening_side=1,
                  profile_fields=list(full.FIELDS), profile_bounds=[list(v) for v in full.BOUNDS],
                  coverage_grid_m=dict(side_to_side=full.WIDTH_EDGES.tolist(),
                                       endline_to_net=full.DEPTH_EDGES.tolist()),
                  on_target_radius_m=full.WITHIN_M,
                  rationale='Paired 12-start engineering pilot on the first visit of the untouched TT240 physical release IDs, with disjoint new seeds. Compare TT37 reach to a new bounce-space uniform reactive opponent with the exact same frozen TT211 short-origin post-32 ordinary motor bank. Use the standard centered arm and two fixed 384x288 RGB cameras at 30 Hz, ordinary encoder sensing and 60 Hz control. Every draw and every natural point counts, including no legal opening. Pause only at assigned completed-game boundaries. The stationary 35-cell calibration and 12 near-edge tests are separate finite-contact delivery diagnostics on one recorded launch, and are never counted as learned games. No kick, target clipping/replacement, resampling, modified referee, enlarged reach or injected privileged observation for the near policy. Keep all faults, misses and separated native contacts.')
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError('Prospective assignment changed')
    if not PLAN.exists():
        _write(PLAN, design)
    print('Sealed TT243', [c['id'] for c in held], 'and', len(diagnostic), 'stationary probes', flush=True)
    return design


def checked(feeds=FEEDS):
    p = _read(PLAN)
    if _hash(feeds) != p['feeds'] or any(_hash(Path(f)) != h for f, h in p['inputs'].items()):
        raise ValueError('Sealed plan inputs changed')
    return p


@contextmanager
def activated(profile='full'):
    """Only override the in-scope course arena and its independent draw validator."""
    if profile == 'reach':
        yield
        return
    if profile != 'full':
        raise ValueError(f'Unknown TT243 condition {profile}')

    def expected(c, leg, protocol, _legacy_rng):
        if protocol != 'random' or 'diagnostic_target' in c:
            raise ValueError('A full-table game must use the unfiltered random opponent')
        return full.draw(c, leg), full.PROFILE

    with (patch.object(prior.mpc, 'arena', full.arena), patch.object(prior.course, 'draw', expected)):
        yield


def validate_row(a, number, c, row, profile, cap):
    if a.launches != number + 1 or row['placements']['card'] != c:
        raise ValueError('Point not played forward from exactly one assigned physical launch')
    if audit(row['events'], opening_side=1) != row['score']:
        raise ValueError('Score not witnessed by native contacts, separations and landings')
    requests = row['placements']['requested']
    hits = [e for e in row['events'] if e['kind'] == 'contact' and e['side'] == 1]
    for leg, req in enumerate(requests):
        value = (c['diagnostic_target'] if leg == 0 and 'diagnostic_target' in c else
                 full.draw(c, leg) if profile == 'full' else old.draw(c, leg, 'random', None)[0])
        label = ('grid' if leg == 0 and 'diagnostic_target' in c else
                 full.PROFILE if profile == 'full' else 'random')
        if req['leg'] != leg or list(value) != req['target'] or req['draw'] != label:
            raise ValueError('Non-independent requested aim')
        if leg and (req['reception'] > len(hits) or req['reception'] <= requests[leg-1]['reception']
                    or hits[req['reception']-1]['time'] > req['time_s']):
            raise ValueError('Random draw lacks actual preceding near paddle contact')
    t = float(a.data.time)
    steps = len(row['actions'])
    if not ((steps - 1)*a.control_dt - 1e-6 <= t <= steps*a.control_dt + 1e-6):
        raise ValueError('Native time reset, point skipped, or command count changed')
    events = row['events']
    last = len(events) - 1
    # MuJoCo can report the end of a contact on the same substep as the
    # referee's final bounce. Keep all of these events in the hash and score.
    if a.terminated or a.truncated:
        while last > 0 and events[last]['kind'] == 'separation' and events[last]['time'] == t:
            last -= 1
    end = events[last]['kind']
    if last < len(events) - 1 and events[last]['time'] != t:
        raise ValueError('Recorded physical actions continued after the final event')
    if end not in ('point', 'timeout', 'let') and row['score']['returns'] < cap:
        raise ValueError('Only natural finish or full 240-return game ceiling is authorized')
    row['tt243'] = dict(profile=profile, stop=end, wall_s=None, native_game_s=t, native_steps=a.steps,
                        launches=1, event_sha256=digest_json(row['events']), far_plan=a.partner.reports,
                        far_motor=dict(observed_speed_mps=a.partner.max_speed,
                                       observed_angular_speed_rad_s=a.partner.max_angular_speed,
                                       observed_force_n=a.partner.max_force))


def evaluate(args, source, plan, out, profile='full', actor=ContinuePlayer):
    """Run the existing model/course under a selected opponent, keeping native receipts."""
    play = prior.mpc.play

    def instrument(*a, **kw):
        st = monotonic()
        env, c, cap = a[0], a[7], a[13]
        launches = env.launches
        result = play(*a, **kw)
        validate_row(env, launches, c, result, profile, cap)
        result['tt243']['wall_s'] = monotonic() - st
        return result

    if out.exists():
        rows = _read(out)['rows']
        if rows and rows[0]['tt243']['profile'] != profile:
            raise ValueError('Cannot resume under a different opponent')
    with (activated(profile), patch.object(prior.season, 'Player', actor),
          patch.object(prior.mpc, 'play', instrument)):
        prior.drill.history.learner.evaluate(args, source, plan, out)


def games(profile, feeds):
    p = checked(feeds)
    out = ROOT / (profile + '.json.gz')
    evaluate(argparse.Namespace(n=len(p['assessment']), mode='frozen', deck='assessment', cap=p['cap'],
                                feeds=feeds, resume=out.exists()), SOURCE, PLAN, out, profile)


def stationary_grid(feeds):
    p = checked(feeds)
    shot = prior.mpc.measured_launches(feeds)[GRID_RELEASE]
    output = ROOT / 'stationary.json.gz'
    receipt = dict(schema=full.PROFILE, mode='nonlearning-stationary-physical-diagnostic',
                   plan_sha256=_hash(PLAN), shot=shot, ready=p['ready'], rows=[])
    if output.exists():
        old = _read(output)
        if any(old[k] != receipt[k] for k in receipt if k != 'rows'):
            raise ValueError('Cannot resume a different diagnostic')
        receipt = old
    with centered(p['ready']), closing(full.arena()) as a:
        commands = np.zeros(a.action_size)
        start = len(receipt['rows'])
        for j, c in enumerate(p['diagnostic'][start:], start):
            a.launch(shot, card=c)
            a.partner.reset(seed=c['seed'])
            z = []
            original = a._contacts

            def capture(incoming):
                original(incoming)
                z.append([float(a.data.time), *a.ball, *a.velocity, *a.spin])

            actions = []
            t = monotonic()
            with patch.object(a, '_contacts', capture):
                while True:
                    _, _, done, capped, _ = a.exchange(commands, FAR_COMMAND)
                    actions.append(commands.tolist())
                    if done or capped:
                        break
            events = a.events
            row = dict(shot=shot, actions=actions, events=events, score=audit(events, opening_side=1),
                       placements=a.point_placements(), motor_audit=a.motor_audit())
            validate_row(a, j - start, c, row, 'full', p['cap'])
            far_departure = next((e['time'] for e in events if e['kind']=='separation' and
                                  e.get('collider')=='rival_racket'), None)
            row['attained_substeps'] = [v for v in z if far_departure is not None and v[0] >= far_departure]
            row['tt243']['wall_s'] = monotonic() - t
            receipt['rows'].append(row)
            _write(output, receipt)
            replies = row['placements']['delivered']
            result = replies[0]['near_bounce']['location'] if replies else None
            print('grid', j+1, c['diagnostic_target'][:2], result, row['events'][-1]['reason'], flush=True)


def coverage_grid(points):
    points = np.asarray(points).reshape(-1, 2)
    counts, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=(full.DEPTH_EDGES, full.WIDTH_EDGES))
    return counts.astype(int).tolist()


def series(values, *, vector=False):
    if not len(values):
        return None
    return np.quantile(values, [0, .10, .50, .90, 1], axis=0 if vector else None).tolist()


def exchange_attempts(c, row, profile):
    requests = row['placements']['requested']
    delivered = row['placements']['delivered']
    events = row['events']
    if len(delivered) != row['score']['opponent'] or sum(d['near_landed'] for d in delivered) != row['score']['learner']:
        raise ValueError('Requested and delivered shot ledger does not cover physical score')
    for i, req in enumerate(requests):
        end = requests[i+1]['time_s'] if i+1 < len(requests) else float('inf')
        window = [e for e in events if req['time_s'] <= e['time'] < end]
        near = next((e for e in window if e['kind']=='legal_return' and e['side']==1), None)
        struck = next((e for e in window if e['kind']=='contact' and e['side']==-1), None)
        far = next((e for e in window if e['kind']=='legal_return' and e['side']==-1), None)
        separation = next((e for e in window if e['kind']=='separation' and e.get('collider')=='rival_racket'), None)
        attempt = dict(release=c['id'], leg=i, requested=req['target'], bounce=None, status=None,
                       far_contact=struck is not None, previous_legal_to_far=near is not None)
        if far is not None:
            offer = delivered[i]
            if not (struck and separation and offer['near_bounce'] == far and offer['leg'] == i):
                raise ValueError('Found physical far landing without its matching request and contact')
            bounce = far['location'][:2]
            error = float(np.linalg.norm(np.asarray(bounce) - req['target'][:2])) if profile=='full' else None
            attempt.update(bounce=bounce, target_error_m=error, received_line=offer['receive_line'],
                           near_contact=offer['near_contact'] is not None, near_landed=offer['near_landed'],
                           far_outgoing_speed_mps=float(np.linalg.norm(separation['velocity'])),
                           far_outgoing_spin_rad_s=float(np.linalg.norm(separation['spin'])))
            attempt['status'] = ('legal_unspecified_bounce' if profile != 'full' else
                                 'legal_within_10cm' if error <= full.WITHIN_M else 'legal_placement_miss')
        else:
            attempt['status'] = ('far_hit_no_legal_landing' if struck is not None else
                                 'far_no_contact_after_legal_incoming' if near is not None else 'prior_near_flight_invalid')
            attempt['reason'] = events[-1].get('reason')
        yield attempt


def describe(cards, rows, profile):
    pairs = list(zip(cards, rows, strict=True))
    shots = [j for c, row in pairs for j in exchange_attempts(c, row, profile)]
    legal = [j for j in shots if j['bounce'] is not None]
    first = [j for j in shots if j['leg']==0]
    subsequent = [j for j in shots if j['leg']>0]
    own = np.array([r['score']['learner'] for r in rows], dtype=int)
    opponent = np.array([r['score']['opponent'] for r in rows], dtype=int)
    alternating = own + opponent
    def scores(x):
        return dict(total=int(x.sum()), zero=int(sum(x==0)), median=float(np.median(x)) if len(x) else None,
                    maximum=int(x.max()) if len(x) else 0,
                    thresholds={str(n):int(sum(x>=n)) for n in (5, 15, 30, 100)})
    def subset(attempts):
        physical = [j for j in attempts if j['bounce'] is not None]
        received = [j['received_line'] for j in physical if j['received_line'] is not None]
        wanted = [j['requested'][:2] for j in attempts]
        attained = [j['bounce'] for j in physical]
        target_groups = ({'within_10cm': [j for j in physical if j['target_error_m'] <= full.WITHIN_M],
                         'off_aim': [j for j in physical if j['target_error_m'] > full.WITHIN_M]}
                         if profile=='full' else {'not_a_bounce_target': physical})
        return dict(requests=len(attempts), legal_near_deliveries=len(physical),
                    unique_aims=len({tuple(j['requested']) for j in attempts}),
                    status=dict(Counter(j['status'] for j in attempts)),
                    requested_xy_quantiles_m=series(wanted, vector=True) if profile=='full' else None,
                    requested_bounce_grid=coverage_grid(wanted) if profile=='full' else None,
                    attained_bounce_xy_quantiles_m=series(attained, vector=True),
                    attained_bounce_grid=coverage_grid(attained),
                    near_touch_grid=coverage_grid([j['bounce'] for j in physical if j['near_contact']]),
                    near_legal_reply_grid=coverage_grid([j['bounce'] for j in physical if j['near_landed']]),
                    same_cell=sum(coverage_grid([l])==coverage_grid([r]) for l,r in
                                  ((j['requested'][:2],j['bounce']) for j in physical)) if profile=='full' else None,
                    bounce_error_m=series([j['target_error_m'] for j in physical]) if profile=='full' else None,
                    target_outcomes={name:dict(legal_deliveries=len(group), near_touched=sum(j['near_contact'] for j in group),
                                               near_legally_replied=sum(j['near_landed'] for j in group))
                                     for name, group in target_groups.items()},
                    far_outgoing_speed_mps=series([j['far_outgoing_speed_mps'] for j in physical]),
                    far_outgoing_spin_rad_s=series([j['far_outgoing_spin_rad_s'] for j in physical]),
                    common_post_bounce_plane=dict(y_m=-1.10, reached=len(received),
                        xyz_m=series([j['xyz'] for j in received], vector=True),
                        velocity_mps=series([j['velocity'] for j in received], vector=True)))
    return dict(games=len(rows), arm=scores(own), opponent=scores(opponent), alternating=scores(alternating),
                all=subset(shots), first=subset(first), later=subset(subsequent),
                arm_no_delivery_zeros=int(sum((own==0) & (opponent==0))),
                arm_receiving_zeros=int(sum((own==0) & (opponent>0))),
                terminal_reasons=dict(Counter(r['events'][-1].get('reason', r['tt243']['stop']) for r in rows)),
                ending_winners=dict(Counter(r['events'][-1].get('winner', 'cap_or_let') for r in rows)),
                cost=dict(control_steps=sum(len(r['actions']) for r in rows),
                          rgb_pairs=sum((len(r['actions'])+1)//2 for r in rows if 'runtime_cpu_s' in r),
                          cpu_s=sum(r['runtime_cpu_s'] for r in rows) if all('runtime_cpu_s' in r for r in rows) else None,
                          wall_s=sum(r['tt243']['wall_s'] for r in rows),
                          native_s=sum(r['tt243']['native_game_s'] for r in rows),
                          far_plan_calls=sum(len(r['tt243']['far_plan']) for r in rows),
                          far_isolated_bounces_tested=sum(m.get('tested',0) for r in rows for m in r['tt243']['far_plan']),
                          far_planner_verifications=sum(m.get('verified',0) for r in rows for m in r['tt243']['far_plan'])),
                each=[dict(release=c['id'], draws=len(r['placements']['requested']),
                           arm=r['score']['learner'], opponent=r['score']['opponent'],
                           ending=r['events'][-1].get('reason'),
                           event_sha256=r['tt243']['event_sha256']) for c,r in pairs])


def report(feeds=FEEDS, *, partial=False):
    p = checked(feeds)
    outputs = {}
    for name in ('full', 'reach', 'stationary'):
        path = ROOT / (name+'.json.gz')
        if partial and not path.exists():
            continue
        d = _read(path)
        diag = name=='stationary'
        assigned = p['diagnostic' if diag else 'assessment']
        if (d['plan_sha256'] != _hash(PLAN) or len(d['rows']) > len(assigned)
                or (not diag and d['cards'] != assigned) or (not partial and len(d['rows']) != len(assigned))):
            raise ValueError('Roster changed or unfinished')
        rows = d['rows']
        if (not diag and any(r['memory']['before'] != r['memory']['after'] or
                             r['memory']['before'] != _read(SOURCE)['rows'][-1]['memory']['after'] for r in rows)):
            raise ValueError('Frozen near player changed')
        outs = dict(tape_sha256=_hash(path), assigned=len(assigned),
                    **describe(assigned[:len(rows)], rows, 'reach' if name=='reach' else 'full'))
        if diag:
            for key, sub in (('cell_centers', 'center-grid'), ('near_margins', 'margin')):
                pairs = [(c,r) for c,r in zip(assigned[:len(rows)],rows,strict=True) if c['diagnostic']==sub]
                if pairs:
                    outs[key] = describe(*zip(*pairs), 'full')['first']
        outputs[name] = outs
    _write(ROOT/('partial.json' if partial else 'results.json'),
           dict(plan_sha256=_hash(PLAN), coverage_grid=p['coverage_grid_m'],
                quantiles=[0,.10,.50,.90,1.], groups=outputs,
                methods={'runner_sha256': _hash(Path(__file__)), 'opponent_sha256': _hash(Path(full.__file__))},
                station=dict(near_base_y_m=-1.745, fixed_base=True, camera_Hz=30, camera_views=2, control_Hz=60,
                             far_max_linear_speed_mps=full.LINEAR_SPEED, far_max_angular_speed_rad_s=full.ANGULAR_SPEED,
                             far_max_force_n=full.MASS*full.LINEAR_ACCELERATION),
                scope='Grid rows start stationary from one common measured incoming flight. Games use held and unfiltered real draws. Native contact coordinates, not requested coordinates, define coverage. TT37 target is a postbounce reception line, so it has no bounce-target error. A legal but off-aim ball still counts for the near score. Outgoing feeds are not replayed after a physical rally ends.'))


def map_coverage():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    p = _read(PLAN)
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 4.27), sharex=True, sharey=True, layout='constrained')
    colors = dict(request='#266a8b', legal='#25364a', reply='#08814b', fault='#d47632')
    for name, ax, title in zip(('stationary', 'full', 'reach'),axes,
                               ('Physical placement checks', 'Full-table random games', 'TT37 reach games'), strict=True):
        d = _read(ROOT/(name+'.json.gz'))
        cards = p['diagnostic' if name=='stationary' else 'assessment']
        for c,r in zip(cards,d['rows'],strict=True):
            attempts = list(exchange_attempts(c,r,'reach' if name=='reach' else 'full'))
            for t in attempts[:1] if name=='stationary' else attempts:
                x,y = t['requested'][:2]
                if name!='reach':
                    ax.scatter(x,y,marker='x',s=21,color=colors['request'],linewidths=1.1,zorder=2)
                if t['bounce'] is None:
                    if name!='reach':
                        ax.scatter(x,y,marker='o',s=32,facecolors='none',edgecolors=colors['fault'],linewidths=1.,zorder=3)
                    continue
                bx,by=t['bounce']
                if name!='reach':
                    ax.plot((x,bx),(y,by),'-',color=colors['request'],alpha=.48,lw=.8,zorder=1)
                ax.scatter(bx,by,s=21 if t['near_landed'] else 13,
                           color=colors['reply'] if t['near_landed'] else colors['legal'],zorder=3,alpha=.83)
        ax.set_title(title,fontsize=12,pad=10)
        ax.set_xlabel('Side-to-side position (m)')
        ax.set_aspect('equal')
        ax.set_xlim(-.795,.795)
        ax.set_ylim(-1.41,.04)
        ax.set_xticks(full.WIDTH_EDGES,minor=True)
        ax.set_yticks(full.DEPTH_EDGES,minor=True)
        ax.grid(which='minor',color='#d6e1e5',linewidth=.75)
        for bound in full.DEPTH_EDGES[[0,-1]]:
            ax.hlines(bound,-.7625,.7625,color='#5c6d79',lw=1,alpha=.7)
    axes[0].set_ylabel('Near-half depth (m) · net at 0')
    from matplotlib.lines import Line2D
    legend = [Line2D([],[],color=color,marker=marker,lw=0,label=label,markersize=5)
              for key,marker,label in [('request','x','Requested'),('legal','o','Legal bounce'),
                                       ('reply','o','Legal arm return'),('fault','o','No delivery')]
              for color in [colors[key]]]
    legend[-1].set_markerfacecolor('none')
    fig.legend(handles=legend,loc='outside upper center',ncol=4,frameon=False)
    fig.savefig(ROOT/'bounce-coverage.png',dpi=168,metadata={'Software':'TT243'})
    plt.close(fig)


def replay(feeds=FEEDS):
    from . import tt37_joint_report as witness
    p = checked(feeds)
    output = ROOT/'independent-replay.json'
    receipt = _read(output) if output.exists() else {}
    for name in ('full', 'reach'):
        source = ROOT/(name+'.json.gz')
        if name in receipt and receipt[name]['tape_sha256'] == _hash(source):
            continue
        doc = _read(source)
        if doc['cards'] != p['assessment'] or len(doc['rows']) != len(doc['cards']):
            raise ValueError('Only finished benchmark conditions get a replay witness')
        ix = max(range(len(doc['rows'])), key=lambda i: doc['rows'][i]['score']['learner'])
        c, row = doc['cards'][ix], doc['rows'][ix]
        with patch.object(witness, 'arena', GAME_PROFILE[name]):
            result = witness.replay_case(doc['ready'], 'random', c, row)
        if result['event_sha256'] != row['tt243']['event_sha256'] or result['launches'] != 1:
            raise ValueError('Native replay not identical')
        receipt[name] = dict(tape_sha256=_hash(source), index=ix, **result)
        _write(output, receipt)
        print('replay', name, c['id'], result['own'], result['clearance'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('seal', 'full', 'reach', 'grid', 'report', 'partial', 'replay', 'plot'))
    ap.add_argument('--feeds', type=Path, default=FEEDS)
    args = ap.parse_args()
    if args.stage == 'seal':
        seal(args.feeds)
    elif args.stage == 'grid':
        stationary_grid(args.feeds)
    elif args.stage in ('report', 'partial'):
        report(args.feeds, partial=args.stage=='partial')
    elif args.stage == 'replay':
        replay(args.feeds)
    elif args.stage == 'plot':
        map_coverage()
    else:
        games(args.stage, args.feeds)
