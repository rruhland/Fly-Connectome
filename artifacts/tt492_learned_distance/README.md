# Learning which differences between past observations matter

Two arm and ball states that look close numerically can require different joint corrections. TT492 learned a new distance between public camera and encoder samples by estimating how each difference affected the five teacher corrections in past games. The correction rule, observations and original direct base were fixed. The distance retained half the original squared distance and assigned the rest to directions with high measured sensitivity. The approach draws on [Trivedi and Wang's expected Jacobian outer product](https://arxiv.org/abs/2006.03550).

On held releases, active command RMS decreased from 0.3888 to 0.3867 (0.54%). Inactive error decreased from 0.0729 to 0.0718. The 2% active-error threshold was fixed before fitting. This small change did not advance to native play. The 16 unused TT491 starts remain unopened. The base learner is unchanged.

[Per-release grades](grade.json) · [Protocol](protocol.json)
