from __future__ import annotations

from arena.schemas import ArgumentPhaseResult, JudgmentPhaseResult, ScoreSummary


def compute_scores(
    judgments: list[JudgmentPhaseResult],
    models: list[str],
    arguments: list[ArgumentPhaseResult] | None = None,
) -> list[ScoreSummary]:
    model_to_received: dict[str, list[int]] = {m: [] for m in models}
    model_to_given: dict[str, int] = {m: 0 for m in models}
    model_argument_status: dict[str, str] = {m: "success" for m in models}

    if arguments is not None:
        for a in arguments:
            if a.model in model_argument_status and not a.success:
                model_argument_status[a.model] = "failed"

    for jr in judgments:
        if not jr.success or jr.batch is None:
            continue
        judge = jr.judge_model
        for ji in jr.batch.judgments:
            if ji.target_model == judge:
                continue
            if ji.target_model not in model_to_received:
                continue
            model_to_received[ji.target_model].append(ji.score)
            model_to_given[judge] += ji.score

    successful_arg_models = set()
    if arguments is not None:
        successful_arg_models = {
            a.model for a in arguments if a.success
        }

    successful_judges: set[str] = set()
    for jr in judgments:
        if jr.success and jr.batch is not None:
            successful_judges.add(jr.judge_model)

    summaries: list[ScoreSummary] = []
    for model in models:
        scores = model_to_received[model]
        received = sum(scores)
        given = model_to_given[model]
        avg = (sum(scores) / len(scores)) if scores else 0.0

        if arguments is not None and model not in successful_arg_models:
            expected = 0
        else:
            expected = len(successful_judges - {model})

        summaries.append(
            ScoreSummary(
                model=model,
                received_score=received,
                given_score_sum=given,
                average_received_score=round(avg, 2),
                rank=0,
                num_judgments_received=len(scores),
                argument_status=model_argument_status[model],
                expected_num_judgments=expected,
            )
        )

    summaries.sort(
        key=lambda s: (-s.received_score, -s.average_received_score, s.model)
    )
    for i, s in enumerate(summaries):
        s.rank = i + 1

    return summaries


def build_pairwise_matrix(
    judgments: list[JudgmentPhaseResult],
    models: list[str],
) -> dict[str, dict[str, str]]:
    matrix: dict[str, dict[str, str]] = {}
    for judge in models:
        row: dict[str, str] = {}
        for target in models:
            if judge == target:
                row[target] = "SELF"
            else:
                row[target] = ""
        matrix[judge] = row

    for jr in judgments:
        if not jr.success or jr.batch is None:
            judge = jr.judge_model
            if judge in matrix:
                for target in matrix[judge]:
                    if matrix[judge][target] == "":
                        matrix[judge][target] = "ERR"
            continue
        judge = jr.judge_model
        for ji in jr.batch.judgments:
            if judge in matrix and ji.target_model in matrix[judge]:
                matrix[judge][ji.target_model] = str(ji.score)

    return matrix
