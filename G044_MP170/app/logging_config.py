"""JSON logging: every log record becomes ONE line of JSON on stdout.

Example line:
{"time": "2026-11-26T10:15:02+00:00", "level": "INFO", "logger": "mp170-api",
 "message": "prediction", "prediction": 412.3, "latency_ms": 3.1, ...}

We log to the screen (stdout) only, never to a file: in Docker and Kubernetes
the platform collects stdout for us (`docker logs`, `kubectl logs`).
"""

import json
import logging
import sys
from datetime import datetime, timezone

# Fields that every LogRecord has; anything else was passed by us through `extra=`
_STANDARD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Turn a LogRecord into a single JSON line."""

    def format(self, record):
        entry = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # add the extra fields, e.g. logger.info("prediction", extra={"prediction": 412.3})
        for key, value in vars(record).items():
            if key not in _STANDARD_FIELDS:
                entry[key] = value
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def get_logger(name="mp170-api"):
    """A logger that writes JSON lines to stdout. Safe to call more than once."""
    logger = logging.getLogger(name)
    if not logger.handlers:                      # don't add a second handler on reload
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False                 # don't print each line twice via the root logger
    return logger
