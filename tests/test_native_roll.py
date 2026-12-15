from scripts.continual import native_roll_score as score


def test_reconstruct_commands_and_recount():
    r = score.report()
    assert r==score._read(score.ROOT/'results.json')
    assert len(r['hard'])==7 and r['stable']==[13,15]
    assert r['summary']['capped']['stable']==r['stable']
    assert len(r['summary']['static']['nominal'])==5
    assert not any(r['cases']['17'][k]['stable'] for k in score.ROLES)
