"""Tests for JSON logging configuration (app/logging_config.py)."""

import json
import logging

from app.logging_config import JsonFormatter, get_logger


def test_json_formatter_valid_json_with_standard_keys():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="test message",
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    entry = json.loads(output)

    for key in ("time", "level", "logger", "message"):
        assert key in entry, f"Missing required key '{key}' in JSON log output"

    assert entry["level"] == "INFO"
    assert entry["logger"] == "test_logger"
    assert entry["message"] == "test message"


def test_json_formatter_extras_appear_as_top_level_keys():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="prediction",
        args=(),
        exc_info=None,
    )
    record.prediction = 123.45
    record.inputs = {"locality": "Old Town", "temp_c": 12.0}

    output = formatter.format(record)
    entry = json.loads(output)

    assert entry["prediction"] == 123.45
    assert entry["inputs"] == {"locality": "Old Town", "temp_c": 12.0}


def test_json_formatter_exc_info_adds_error_key():
    formatter = JsonFormatter()
    try:
        raise ValueError("test exception for logging")
    except ValueError:
        import sys
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="test_logger",
        level=logging.ERROR,
        pathname="test.py",
        lineno=20,
        msg="an error occurred",
        args=(),
        exc_info=exc_info,
    )
    output = formatter.format(record)
    entry = json.loads(output)

    assert "error" in entry, "Log entry must contain 'error' key when exc_info is present"
    assert "ValueError: test exception for logging" in entry["error"]


def test_get_logger_singleton_behavior():
    logger_name = "test-logger-x"
    existing = logging.getLogger(logger_name)
    existing.handlers.clear()

    l1 = get_logger(logger_name)
    l2 = get_logger(logger_name)

    assert l1 is l2, "get_logger called with same name must return the exact same Logger instance"
    assert len(l1.handlers) == 1, "Logger must have exactly one handler"
    assert isinstance(l1.handlers[0].formatter, JsonFormatter), "Handler must use JsonFormatter"
    assert l1.propagate is False, "Logger propagate must be False"
