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

from redis import Redis, RedisError

WORKER_QUEUES_KEY = "operations:worker_queues"
MAX_AGE_SECONDS = 180  # three missed beats


def main() -> int:
    try:
        node = f"{os.environ['WORKER_NODE_NAME']}@{socket.gethostname()}"
        # The same address app.services.redis_pool writes the heartbeat to.
        client = Redis(
            host=os.environ.get("REDIS_CACHE_HOST") or os.environ.get("REDIS_HOST", "localhost"),
            port=int(os.environ.get("REDIS_CACHE_PORT") or os.environ.get("REDIS_PORT", "6379")),
            db=int(os.environ.get("CACHE_REDIS_DB", "2")),
            socket_timeout=5,
        )
        raw = client.hget(WORKER_QUEUES_KEY, node)
        if raw is None:
            print(f"no heartbeat for {node}", file=sys.stderr)
            return 1
        seen_at = datetime.fromisoformat(json.loads(raw)["seen_at"])
    except (RedisError, KeyError, ValueError) as exc:
        print(f"worker health check failed: {exc!r}", file=sys.stderr)
        return 1
    age = (datetime.now(timezone.utc) - seen_at).total_seconds()
    if age > MAX_AGE_SECONDS:
        print(f"{node} heartbeat is {age:.0f}s old", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
