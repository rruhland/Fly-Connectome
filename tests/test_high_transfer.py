from scripts.continual import high_transfer as run, high_transfer_score as score


def test_allocation_and_native_comparisons():
    allocation = run._read(run.deck.DECK)
    assert all(run.digest(k)==v for k,v in allocation['pins'].items())
    d = score.report()
    assert d == run._read(run.ROOT/'results.json')
    assert [d['panels'][k]['total'] for k in run.ALL]==[24,25,30]
    assert all(p['zeros']==2 and p['median']==1 for p in d['panels'].values())
    assert sum(d['checks']['central']['leads'])==67
    assert {k for k,v in d['contrasts'].items() if v['passed']}=={'high_central'}
    losses = [r for r in d['contrasts']['stock_central']['records'] if r['net']<0]
    assert {r['launch'] for r in losses}=={6722,10723}
    assert all(r['lead']==0 for r in losses)


def test_edge_miss_and_next_serve():
    with run.context():
        for role in run.ALL:
            game = run._read(run.job.folder(3,role)/'fixed-01.json.gz')
            a,b = game['points']
            assert a['card']['id']==4493 and a['reason']=='opponent_miss'
            assert [v['legal'] for v in a['credit']]==[True]
            assert b['card']['id']==12974 and b['opening_count']==1
            assert b['reason']=='arm_fault' and b['credit'][0]['legal']
            assert not b['credit'][-1]['legal']
            assert run._read(run.ROOT/'results.json')['panels'][role]['scores'][13]==len(b['credit'])
