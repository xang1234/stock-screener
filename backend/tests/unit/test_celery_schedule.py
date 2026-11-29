from app.celery_app import celery_app
from app.tasks.market_queues import SHARED_DATA_FETCH_QUEUE


def test_cot_schedule_runs_weekdays_at_1700_eastern():
    entry = celery_app.conf.beat_schedule["cot-refresh-weekday"]
    schedule = entry["schedule"]

    assert entry["task"] == "app.interfaces.tasks.cot_tasks.refresh_cot"
    assert entry["options"]["queue"] == SHARED_DATA_FETCH_QUEUE
    assert schedule._orig_hour == 17
    assert schedule._orig_minute == 0
    assert schedule._orig_day_of_week == "1-5"
    assert str(schedule.tz) == "America/New_York"
    assert celery_app.conf.task_routes[entry["task"]] == {
        "queue": SHARED_DATA_FETCH_QUEUE
    }
    assert "app.interfaces.tasks.cot_tasks" in celery_app.conf.include


def test_factor_returns_refresh_runs_sundays_on_the_shared_data_fetch_queue():
    entry = celery_app.conf.beat_schedule["weekly-factor-returns-refresh"]

    assert entry["task"] == "app.tasks.factor_returns_tasks.refresh_factor_returns"
    assert entry["options"]["queue"] == SHARED_DATA_FETCH_QUEUE
    assert entry["schedule"]._orig_day_of_week == 0
    assert celery_app.conf.task_routes[entry["task"]] == {"queue": SHARED_DATA_FETCH_QUEUE}
    assert "app.tasks.factor_returns_tasks" in celery_app.conf.include
    # A worker imports the included modules; the beat entry's name must be a task they register.
    celery_app.loader.import_default_modules()
    assert entry["task"] in celery_app.tasks
