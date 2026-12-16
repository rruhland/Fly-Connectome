from scripts.continual import game_contrast_score as score


def test_rebuild_contrasts():
    assert score.report()==score._read(score.ROOT/'results.json')
