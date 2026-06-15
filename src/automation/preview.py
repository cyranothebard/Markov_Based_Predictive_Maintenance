"""Lightweight automation preview (no full workflow orchestration)."""


def build_automation_preview(risk_threshold_exceeded: bool, recommendation: str) -> dict:
    """Return a simple preview payload for future BridgeOps Automation Layer integration."""
    if risk_threshold_exceeded:
        return {
            "risk_threshold_exceeded": True,
            "recommendation_generated": recommendation,
            "maintenance_review_task_triggered": True,
        }
    return {
        "risk_threshold_exceeded": False,
        "recommendation_generated": recommendation,
        "maintenance_review_task_triggered": False,
    }
