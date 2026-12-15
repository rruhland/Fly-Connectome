from scripts.continual import prepared_fresh_score as score


def test_sensitivity_removes_comparison_if_either_has_a_miss():
    def game(n,miss):
        return dict(returns=n,points=[dict(reason='opponent_miss' if miss else 'arm_fault')])
    games = dict(stock=[game(3,False),game(2,True),game(4,False)],
                 prepared=[game(5,False),game(3,False),game(1,True)])
    assert score.clean(games)==dict(n=1,sums=[3,5])


def test_reconstruct_new_games():
    d = score.report()
    assert d==score._read(score.ROOT/'results.json')
    allocation = score._read(score.run.DECK)['deck']
    records = d['comparison']['records']
    with score.run.context():
        for role in ('stock',score.ROLE):
            for i,(record,card) in enumerate(zip(records,allocation['assessment'],strict=True)):
                root = score.job.folder(i//4,role)
                points = score._read(root/f'fixed-{i%4:02}.json.gz')['points']
                assert points[0]['card']['id']==card['id']
                played = next(p for p in points if p['reason']!='no_playable_feed')
                assert played['card']['id']==record['launch']
                assert played['opening_count']==0
                if i==14:
                    assert card['id']==12291 and record['launch']==9409 and not points[0]['credit']
    for group in d['panels'].values():
        assert group['outcomes']['arm_fault']==len(group['scores'])==16
        assert group['replies'][0]+group['outcomes'].get('opponent_miss',0)==group['total']
    assert sum(r['delta'] for r in records)==d['comparison']['total']
    assert all(r['change'] is None or r['lead']>0 for r in records)
