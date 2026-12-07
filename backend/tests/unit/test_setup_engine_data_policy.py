"""Tests for Setup Engine data sufficiency and degradation policy."""

from app.analysis.patterns.policy import (
    SetupEngineDataRequirements,
    evaluate_setup_engine_data_policy,
    policy_failed_checks,
    policy_invalidation_flags,
)


def test_policy_returns_ok_when_requirements_met():
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=5,
    )
    assert result["status"] == "ok"
    assert result["failed_reasons"] == []
    assert result["degradation_reasons"] == []


def test_policy_degrades_missing_benchmark_when_allowed():
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=0,
        current_week_sessions=5,
    )
    assert result["status"] == "degraded"
    assert "missing_or_short_benchmark_history" in result["degradation_reasons"]


def test_policy_marks_incomplete_week_without_lookahead():
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=2,
    )
    assert result["status"] == "degraded"
    assert result["requires_weekly_exclude_current"] is True


def test_policy_insufficient_daily_history_is_explicit():
    result = evaluate_setup_engine_data_policy(
        daily_bars=100,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=5,
    )
    assert result["status"] == "insufficient"
    assert "insufficient_daily_bars" in result["failed_reasons"]
    assert "insufficient_data" in policy_failed_checks(result)


def test_policy_benchmark_can_be_required_strictly():
    req = SetupEngineDataRequirements(
        allow_degraded_without_benchmark=False,
    )
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=0,
        current_week_sessions=5,
        requirements=req,
    )
    assert result["status"] == "insufficient"
    assert "insufficient_benchmark_bars" in result["failed_reasons"]
    assert "data_policy:insufficient" in policy_invalidation_flags(result)


def test_policy_daily_bar_boundary_251_is_insufficient():
    result = evaluate_setup_engine_data_policy(
        daily_bars=251,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=5,
    )
    assert result["status"] == "insufficient"
    assert "insufficient_daily_bars" in result["failed_reasons"]


def test_policy_daily_bar_boundary_252_is_ok():
    result = evaluate_setup_engine_data_policy(
        daily_bars=252,
        weekly_bars=52,
        benchmark_bars=252,
        current_week_sessions=5,
    )
    assert result["status"] == "ok"


def test_policy_holiday_week_is_complete_once_every_scheduled_session_traded():
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=4,
        expected_current_week_sessions=4,
    )
    assert result["checks"]["current_week_complete"] is True
    assert result["status"] == "ok"
    assert result["requires_weekly_exclude_current"] is False


def test_policy_holiday_week_mid_week_stays_incomplete():
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=3,
        expected_current_week_sessions=4,
    )
    assert result["checks"]["current_week_complete"] is False
    assert result["status"] == "degraded"


def test_policy_full_week_with_a_missed_session_stays_incomplete():
    result = evaluate_setup_engine_data_policy(
        daily_bars=300,
        weekly_bars=80,
        benchmark_bars=260,
        current_week_sessions=4,
        expected_current_week_sessions=5,
    )
    assert result["checks"]["current_week_complete"] is False
    assert result["status"] == "degraded"
