from hindsight.power import (
    UNIFORM,
    TaskPrior,
    detection_rate,
    minimum_detectable_effect,
    tasks_needed,
)

MIXED = [TaskPrior(1, 1), TaskPrior(0, 2), TaskPrior(2, 0), TaskPrior(1, 0)]


def test_no_effect_is_rarely_called_better() -> None:
    assert detection_rate(MIXED, 30, 3, 0.0, 400, seed=1) < 0.1


def test_detection_grows_with_the_effect_and_the_size() -> None:
    rates = [detection_rate(MIXED, 30, 3, d, 300, seed=2) for d in (0.05, 0.2, 0.4)]
    assert rates == sorted(rates) and rates[-1] > 0.9
    small, large = (detection_rate(MIXED, t, 3, 0.15, 300, seed=2) for t in (10, 80))
    assert small < large


def test_mde_shrinks_with_more_tasks_and_repetitions() -> None:
    few = minimum_detectable_effect(UNIFORM, 10, 1, 300, seed=3)
    more_tasks = minimum_detectable_effect(UNIFORM, 60, 1, 300, seed=3)
    more_reps = minimum_detectable_effect(UNIFORM, 10, 5, 300, seed=3)
    assert few is not None and more_tasks < few and more_reps <= few
    assert detection_rate(UNIFORM, 60, 1, more_tasks, 300, seed=3) >= 0.8


def test_tasks_at_the_ceiling_cannot_show_an_effect() -> None:
    solved = [TaskPrior(50, 0)]
    assert minimum_detectable_effect(solved, 5, 1, 200, seed=4) is None
    assert tasks_needed(solved, 1, 0.2, 100, seed=4, max_tasks=50) is None


def test_tasks_needed_reaches_the_power() -> None:
    needed = tasks_needed(UNIFORM, 2, 0.25, 300, seed=5)
    assert needed is not None
    assert detection_rate(UNIFORM, needed, 2, 0.25, 300, seed=5) >= 0.8
    assert detection_rate(UNIFORM, needed - 1, 2, 0.25, 300, seed=5) < 0.8
