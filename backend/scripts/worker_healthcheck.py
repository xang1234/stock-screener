"""Docker health check for a Celery worker: is its roster heartbeat fresh?

The worker's main process rewrites its operations:worker_queues entry every
60s (app.celery_app._register_worker_queues). Reading it is one Redis call;
`celery inspect ping` imported the whole app on every probe. Only the stdlib
and redis are imported here, so the probe stays small inside the worker.
"""

import json
import os
import socket
import sys
from datetime import datetime, timezone

import redis

WORKER_QUEUES_KEY = "operations:worker_queues"
MAX_AGE_SECONDS = 180  # three missed beats


def main() -> int:
    node = f"{os.environ['WORKER_NODE_NAME']}@{socket.gethostname()}"
    client = redis.Redis(
        host=os.environ.get("REDIS_HOST", "localhost"),
        port=int(os.environ.get("REDIS_PORT", "6379")),
        db=int(os.environ.get("CACHE_REDIS_DB", "2")),
        socket_timeout=5,
    )
    raw = client.hget(WORKER_QUEUES_KEY, node)
    if raw is None:
        print(f"no heartbeat for {node}")
        return 1
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(json.loads(raw)["seen_at"])).total_seconds()
    if age > MAX_AGE_SECONDS:
        print(f"{node} heartbeat is {age:.0f}s old")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
