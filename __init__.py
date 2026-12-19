"""AquaGuard: AI-powered water monitoring, leak detection and wastage prediction."""
from .simulator import simulate_usage, load_csv, BUILDING_TYPES
from .detector import AnomalyDetector, group_incidents, evaluate_detection
from .forecast import UsageForecaster
from .recommender import (
    Recommendation,
    build_recommendations,
    summarize_waste,
    weekly_progress,
    early_warning,
)

__all__ = [
    "simulate_usage", "load_csv", "BUILDING_TYPES",
    "AnomalyDetector", "group_incidents", "evaluate_detection",
    "UsageForecaster",
    "Recommendation", "build_recommendations", "summarize_waste",
    "weekly_progress", "early_warning",
]
