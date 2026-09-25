from prompt2skill.graph.values import beta_mean, wilson_interval


def test_wilson_empty():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_known_value():
    # 8/10 at 90%: center pulled toward 0.5, interval within [0,1]
    lo, hi = wilson_interval(8, 10)
    assert 0.5 < lo < 0.8 < hi < 1.0
    # tighter with more data at the same rate
    lo2, hi2 = wilson_interval(80, 100)
    assert lo2 > lo and hi2 < hi


def test_wilson_bounds_clamped():
    lo, hi = wilson_interval(0, 5)
    assert lo == 0.0 and 0 < hi < 0.5
    lo, hi = wilson_interval(5, 5)
    assert hi == 1.0 and 0.5 < lo < 1.0


def test_beta_mean_smoothing():
    assert beta_mean(0, 0) == 0.5
    assert abs(beta_mean(1, 1) - 2 / 3) < 1e-9
