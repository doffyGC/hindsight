import pytest

from hindsight.stats import Attempt, Interval, bootstrap, pass_hat_k, summarize, verdict

P, F = Attempt(True, 0.10, 60_000), Attempt(False, 0.20, 120_000)


def test_pass_hat_k_is_the_unbiased_estimator() -> None:
    assert pass_hat_k(3, 3, 3) == 1
    assert pass_hat_k(3, 2, 3) == 0
    assert pass_hat_k(4, 3, 2) == pytest.approx(3 / 6)
    assert pass_hat_k(5, 2, 1) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        pass_hat_k(2, 2, 3)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.01, 0.3, "better"),
        (-0.3, -0.01, "worse"),
        (-0.1, 0.2, "inconclusive"),
        (0.0, 0.2, "inconclusive"),
        (None, None, "inconclusive"),
    ],
)
def test_verdict_needs_the_whole_interval_on_one_side(low, high, expected) -> None:
    assert verdict(Interval(0.1, low, high)) == expected


def test_summary_is_paired_by_task_and_costs_count_failed_runs() -> None:
    tasks = [
        {"a": [P, F], "b": [P, P]},  # a 0.5, b 1.0
        {"a": [F, F], "b": [P, F]},  # a 0.0, b 0.5
        {"a": [P, P]},  # b never ran: left out of the difference
    ]
    out = summarize(tasks, ["a", "b"], "a", k=2)
    assert out[("a", "pass_rate")] == pytest.approx((0.5 + 0 + 1) / 3)
    assert out[("b", "delta")] == pytest.approx(0.5)
    # pass^2 per task: a = 0, 0, 1 -> 1/3
    assert out[("a", "pass_k")] == pytest.approx(1 / 3)
    # a: six runs, three passed; cost 3 * 0.10 + 3 * 0.20
    assert out[("a", "cost_per_solve")] == pytest.approx(0.9 / 3)
    assert out[("a", "seconds_per_solve")] == pytest.approx(540 / 3)
    assert ("a", "delta") not in out


def test_no_success_means_no_cost_per_solve() -> None:
    out = summarize([{"a": [F]}], ["a"], None, k=1)
    assert out[("a", "cost_per_solve")] is None and out[("a", "pass_rate")] == 0


def _tasks(n: int, a: list[Attempt], b: list[Attempt]) -> list[dict]:
    return [{"a": a, "b": b} for _ in range(n)]


def test_bootstrap_is_reproducible_and_brackets_the_estimate() -> None:
    tasks = _tasks(10, [P, F, F], [P, P, F])
    stat = lambda s: summarize(s, ["a", "b"], "a", 3)  # noqa: E731
    first = bootstrap(tasks, stat, 500, seed=7)
    assert first == bootstrap(tasks, stat, 500, seed=7)
    delta = first[("b", "delta")]
    assert delta.low <= delta.estimate <= delta.high
    assert delta.estimate == pytest.approx(1 / 3)


def test_a_clear_and_consistent_effect_is_detected() -> None:
    tasks = _tasks(20, [F, F, F], [P, P, P])
    result = bootstrap(tasks, lambda s: summarize(s, ["a", "b"], "a", 3), 300, seed=1)
    assert verdict(result[("b", "delta")]) == "better"
    assert result[("a", "cost_per_solve")].estimate is None


def test_no_difference_is_inconclusive() -> None:
    tasks = _tasks(5, [P, F], [P, F]) + _tasks(5, [P, P], [F, F]) + _tasks(5, [F, F], [P, P])
    result = bootstrap(tasks, lambda s: summarize(s, ["a", "b"], "a", 2), 500, seed=3)
    assert verdict(result[("b", "delta")]) == "inconclusive"
