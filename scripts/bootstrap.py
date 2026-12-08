"""Idempotent one-shot bootstrap: creates DB tables, trains baseline v1 @champion, seeds reference."""

from __future__ import annotations

import json
import logging
import sys
import time

from ml_obs.config import get_settings
from ml_obs.db.store import TelemetryStore
from ml_obs.ml.trainer import bootstrap_baseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bootstrap")


def main() -> int:
    settings = get_settings()
    store = TelemetryStore(settings.telemetry_db_url)

    # Wait briefly for Postgres + MLflow readiness if invoked directly
    for attempt in range(1, 21):
        if store.ping():
            break
        logger.info("Waiting for telemetry database (%d/20)...", attempt)
        time.sleep(2.0)
    else:
        logger.error("Telemetry database unreachable after 20 attempts.")
        return 1

    result = bootstrap_baseline(settings=settings, store=store, n_samples=2500, force=False)
    logger.info("Bootstrap complete: %s", json.dumps(result, default=str, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
