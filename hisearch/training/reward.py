# Modified for HiSearch; see NOTICE.
_INVALID_TOOL_REQUEST_REASON_INDEX = {
    "": -1,
    "malformed_tool_call": 0,
    "wrong_tool_name": 1,
    "invalid_arguments": 2,
    "missing_command": 3,
    "non_string_command": 4,
    "empty_command": 5,
    "command_validation_error": 6,
    "tool_call_limit_exceeded": 7,
}


def hisearch_reward(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    *,
    call_penalty=0.0,
    **kwargs,
):
    """Best alias F1 for valid final answers. Invalid training actions earn -1."""
    extra_info = extra_info or {}
    from hisearch.evaluation.metrics import (
        exact_match_score,
        max_f1_score,
    )  # local import for Ray worker safety

    L = int(extra_info.get("response_token_count", 0))
    hit_max_context = bool(extra_info.get("hit_max_context", False))
    invalid_tool_request = bool(extra_info.get("invalid_tool_request", False))
    invalid_tool_call_count = int(extra_info.get("invalid_tool_call_count", 0) or 0)
    invalid_tool_request_reason = str(extra_info.get("invalid_tool_request_reason", ""))
    invalid_tool_request_reason_index = _INVALID_TOOL_REQUEST_REASON_INDEX.get(
        invalid_tool_request_reason, -1
    )
    executed_calls = sum((extra_info.get("tool_counts") or {}).values())
    tool_limit = int(extra_info.get("tool_call_limit", 0) or 0)
    forced_answer = bool(extra_info.get("forced_final_answer", False))
    rollout_metrics = {
        "metrics/truncate_invalid_mode": float(
            extra_info.get("tool_limit_behavior") == "truncate_invalid"
        ),
        "metrics/tool_call_limit_exceeded": float(
            invalid_tool_request_reason == "tool_call_limit_exceeded"
        ),
        "metrics/tool_call_attempt_count": int(
            extra_info.get("tool_call_attempt_count", 0) or 0
        ),
        "metrics/generated_token_count": int(
            extra_info.get("generated_token_count", 0) or 0
        ),
        "metrics/forced_final_answer": float(forced_answer),
        "metrics/tool_call_limit_reached": float(
            bool(tool_limit and executed_calls >= tool_limit)
        ),
        "metrics/natural_final_answer": 0.0,
        "metrics/natural_final_at_tool_limit": 0.0,
    }

    prediction = (extra_info.get("answer_only_prediction") or "").strip()
    valid = bool(prediction) and not invalid_tool_request
    if not valid:
        prediction = ""
    golden_answers: list[str] = ground_truth.get("golden_answers", [])
    em = (
        1.0
        if (golden_answers and exact_match_score(prediction, golden_answers))
        else 0.0
    )
    f1 = max_f1_score(prediction, golden_answers) if golden_answers else 0.0

    if not valid:
        em = f1 = 0.0
    if extra_info.get("is_validation"):
        score = f1
    else:
        score = f1 - call_penalty * executed_calls if valid else -1.0
    return {
        **rollout_metrics,
        "score": score,
        "reward/total": score,
        "reward/f1": f1,
        "reward/em": em,
        "reward/format_pass": float(valid),
        "reward/failed_rollout": float(hit_max_context and not valid),
        "reward/invalid_tool_request": float(invalid_tool_request),
        "metrics/natural_final_answer": float(valid and not forced_answer),
        "metrics/natural_final_at_tool_limit": float(
            valid and not forced_answer and tool_limit and executed_calls >= tool_limit
        ),
        "metrics/response_token_count": L,
        "metrics/invalid_tool_call_count": invalid_tool_call_count,
        "metrics/invalid_tool_request_reason": invalid_tool_request_reason_index,
    }
