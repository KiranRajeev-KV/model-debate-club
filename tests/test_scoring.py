from __future__ import annotations

from arena.schemas import (
    ArgumentPhaseResult,
    JudgmentBatch,
    JudgmentItem,
    JudgmentPhaseResult,
)
from arena.scoring import build_pairwise_matrix, compute_scores

MODELS = ["model_a", "model_b", "model_c"]


def _make_judgment(
    judge: str, target: str, score: int
) -> JudgmentPhaseResult:
    return JudgmentPhaseResult(
        judge_model=judge,
        success=True,
        batch=JudgmentBatch(
            judge_model=judge,
            topic="test",
            judgments=[
                JudgmentItem(
                    target_model=target,
                    score=score,
                    reason="test",
                    strongest_point="sp",
                    weakest_point="wp",
                )
            ],
        ),
    )


def test_basic_scoring_three_models():
    judgments = [
        _make_judgment("model_a", "model_b", 1),
        _make_judgment("model_a", "model_c", -1),
        _make_judgment("model_b", "model_a", 0),
        _make_judgment("model_b", "model_c", 1),
        _make_judgment("model_c", "model_a", -1),
        _make_judgment("model_c", "model_b", 0),
    ]
    scores = compute_scores(judgments, MODELS)
    scores_by_model = {s.model: s for s in scores}

    assert scores_by_model["model_a"].received_score == -1  # 0 + -1
    assert scores_by_model["model_b"].received_score == 1  # 1 + 0
    assert scores_by_model["model_c"].received_score == 0  # -1 + 1

    # Ranks: b (1), c (0), a (-1)
    assert scores_by_model["model_b"].rank == 1
    assert scores_by_model["model_c"].rank == 2
    assert scores_by_model["model_a"].rank == 3


def test_self_judgment_is_ignored():
    judgments = [
        JudgmentPhaseResult(
            judge_model="model_a",
            success=True,
            batch=JudgmentBatch(
                judge_model="model_a",
                topic="test",
                judgments=[
                    JudgmentItem(
                        target_model="model_a",
                        score=1,
                        reason="self praise",
                        strongest_point="sp",
                        weakest_point="wp",
                    ),
                    JudgmentItem(
                        target_model="model_b",
                        score=1,
                        reason="good",
                        strongest_point="sp",
                        weakest_point="wp",
                    ),
                ],
            ),
        ),
    ]
    scores = compute_scores(judgments, MODELS)
    scores_by_model = {s.model: s for s in scores}

    assert scores_by_model["model_a"].received_score == 0
    assert scores_by_model["model_b"].received_score == 1


def test_invalid_score_outside_range():
    data = {
        "target_model": "model_b",
        "score": 5,
        "reason": "test",
        "strongest_point": "sp",
        "weakest_point": "wp",
    }
    try:
        JudgmentItem(**data)
        assert False, "Should have raised ValidationError"
    except Exception:
        pass


def test_empty_judgments_list():
    scores = compute_scores([], MODELS)
    assert len(scores) == 3
    for s in scores:
        assert s.received_score == 0
        assert s.average_received_score == 0.0
        assert s.num_judgments_received == 0


def test_pairwise_matrix():
    judgments = [
        _make_judgment("model_a", "model_b", 1),
        _make_judgment("model_a", "model_c", -1),
        _make_judgment("model_b", "model_a", 0),
        _make_judgment("model_b", "model_c", 1),
        _make_judgment("model_c", "model_a", -1),
        _make_judgment("model_c", "model_b", 0),
    ]
    matrix = build_pairwise_matrix(judgments, MODELS)

    assert matrix["model_a"]["model_a"] == "SELF"
    assert matrix["model_a"]["model_b"] == "1"
    assert matrix["model_a"]["model_c"] == "-1"
    assert matrix["model_b"]["model_a"] == "0"
    assert matrix["model_c"]["model_b"] == "0"


def test_pairwise_matrix_with_failure():
    judgments = [
        _make_judgment("model_a", "model_b", 1),
        JudgmentPhaseResult(
            judge_model="model_b", success=False, error="fail"
        ),
    ]
    matrix = build_pairwise_matrix(judgments, MODELS)

    assert matrix["model_b"]["model_a"] == "ERR"
    assert matrix["model_a"]["model_b"] == "1"


def test_scoring_with_argument_status():
    judgments = [
        _make_judgment("model_a", "model_b", 1),
        _make_judgment("model_c", "model_a", 0),
    ]
    arguments = [
        ArgumentPhaseResult(model="model_a", success=True),
        ArgumentPhaseResult(model="model_b", success=False, error="fail"),
        ArgumentPhaseResult(model="model_c", success=True),
    ]
    scores = compute_scores(judgments, MODELS, arguments)
    scores_by_model = {s.model: s for s in scores}

    assert scores_by_model["model_a"].argument_status == "success"
    assert scores_by_model["model_b"].argument_status == "failed"
    assert scores_by_model["model_c"].argument_status == "success"


def test_expected_num_judgments():
    """Bug 8: expected_num_judgments tracks how many judges should have judged each model."""
    judgments = [
        _make_judgment("model_a", "model_b", 1),
        _make_judgment("model_a", "model_c", -1),
        _make_judgment("model_b", "model_a", 0),
    ]
    scores = compute_scores(judgments, MODELS)
    scores_by_model = {s.model: s for s in scores}

    # model_a judged by model_b; successful judges = {a, b} minus a = {b} → expected 1
    assert scores_by_model["model_a"].num_judgments_received == 1
    assert scores_by_model["model_a"].expected_num_judgments == 1

    # model_b judged by model_a; same logic
    assert scores_by_model["model_b"].num_judgments_received == 1
    assert scores_by_model["model_b"].expected_num_judgments == 1

    # model_c judged by model_a; successful judges = {a, b} minus c = {a, b} → expected 2, received 1
    assert scores_by_model["model_c"].num_judgments_received == 1
    assert scores_by_model["model_c"].expected_num_judgments == 2
    # model_c expects 2 judgments but only received 1 → missing
    assert scores_by_model["model_c"].expected_num_judgments > scores_by_model["model_c"].num_judgments_received


def test_expected_judgments_with_failed_judge():
    """When a judge fails, targets still expected that judgment but didn't receive it."""
    judgments = [
        _make_judgment("model_a", "model_b", 1),
        JudgmentPhaseResult(
            judge_model="model_b", success=False, error="fail"
        ),
        _make_judgment("model_c", "model_a", -1),
    ]
    scores = compute_scores(judgments, MODELS)
    scores_by_model = {s.model: s for s in scores}

    # model_a expected from model_c only (model_b failed) → expected 1, received 1
    assert scores_by_model["model_a"].num_judgments_received == 1
    assert scores_by_model["model_a"].expected_num_judgments == 1

    # model_b: successful judges = {model_a, model_c} minus self → expected 2
    assert scores_by_model["model_b"].num_judgments_received == 1
    assert scores_by_model["model_b"].expected_num_judgments == 2


def test_expected_judgments_model_with_failed_argument():
    """A model whose argument failed should have 0 expected judgments."""
    arguments = [
        ArgumentPhaseResult(model="model_a", success=True),
        ArgumentPhaseResult(model="model_b", success=False, error="fail"),
        ArgumentPhaseResult(model="model_c", success=True),
    ]
    judgments = [
        _make_judgment("model_a", "model_c", 1),
        _make_judgment("model_c", "model_a", -1),
    ]
    scores = compute_scores(judgments, MODELS, arguments)
    scores_by_model = {s.model: s for s in scores}

    # model_b has failed argument → expected 0
    assert scores_by_model["model_b"].argument_status == "failed"
    assert scores_by_model["model_b"].expected_num_judgments == 0
    assert scores_by_model["model_b"].num_judgments_received == 0
