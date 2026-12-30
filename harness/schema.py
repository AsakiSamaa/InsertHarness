"""Shared evidence and intent fields for named tool calls."""
ARG = {
    "evidence": dict(
        type="string", description="One short observable fact in Chinese, no private reasoning."
    ),
    "intent": dict(
        type="string", description="One short public action objective in Chinese, no reasoning trace."
    ),
}
