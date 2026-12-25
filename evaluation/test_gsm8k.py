from unittest.mock import patch

from evaluation.benchmarks import GSM8k


def test_fractional_answers_do_not_match_integer_references():
    rows = {"question": ["q"] * 3, "answer": ["#### 18", "#### -2", "#### 3"]}
    with patch("evaluation.benchmarks.load_dataset", return_value=rows):
        benchmark = GSM8k()

    metrics = benchmark.compute_metrics([r"\boxed{18.5}", "-2.9", "3.0000000000000001"])

    assert metrics == {"n": 3, "acc": 0.0, "invalid": 0.0}


def test_integer_formats_and_invalid_answers():
    rows = {"question": ["q"] * 8, "answer": ["#### 1,200"] * 8}
    with patch("evaluation.benchmarks.load_dataset", return_value=rows):
        benchmark = GSM8k()

    metrics = benchmark.compute_metrics(
        [
            r"\boxed{$1,200}",
            "1200.0",
            "1.2e3",
            "NaN",
            "inf",
            "1e500",
            "12__00",
            "no answer",
        ]
    )

    assert metrics == {"n": 8, "acc": 3 / 8, "invalid": 5 / 8}
