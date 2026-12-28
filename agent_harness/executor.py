"""Synchronous tool execution with bounded waiting and opt-in retries."""
from __future__ import annotations

import inspect
import json
import threading
import time
from concurrent.futures import Future
from copy import deepcopy
from urllib.error import HTTPError, URLError

from .tools import InvalidArguments, Tool

# A timed-out thread may still be running. Keep its slot until it exits.
_slots = threading.BoundedSemaphore(16)


class InvalidResult(ValueError):
    pass


class ToolBusy(RuntimeError):
    pass


def _attempt(tool, arguments):
    future = Future()

    def worker():
        try:
            value = tool.handler(**deepcopy(arguments))
            try:
                if inspect.iscoroutine(value):
                    value.close()
                    raise InvalidResult()
                json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
                if tool.result_validator is not None and not tool.result_validator(value):
                    raise InvalidResult()
            except Exception as exc:
                raise InvalidResult() from exc
            future.set_result(value)
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            _slots.release()

    if not _slots.acquire(blocking=False):
        raise ToolBusy()
    try:
        threading.Thread(target=worker, daemon=True, name=f"tool-{tool.name}").start()
    except BaseException:
        _slots.release()
        raise
    return future.result(timeout=tool.timeout_seconds)


def classify(exc):
    if isinstance(exc, InvalidArguments):
        return "invalid_arguments", str(exc)
    if isinstance(exc, InvalidResult):
        return "invalid_result", "Result did not pass validation. Verify the outcome."
    if isinstance(exc, ToolBusy):
        return "busy", "Tool worker limit reached."
    if isinstance(exc, HTTPError):
        if exc.code == 429 or exc.code in (500, 502, 503, 504):
            return "transient_http", f"HTTP {exc.code}"
        if exc.code in (401, 403):
            return "permission_denied", "Access denied."
    if isinstance(exc, URLError):
        exc = exc.reason
    if isinstance(exc, TimeoutError):
        return "timeout", "Tool timed out."
    if isinstance(exc, ConnectionError):
        return "connection_error", "Connection failed."
    if isinstance(exc, PermissionError):
        return "permission_denied", "Access denied."
    return "execution_error", "Tool execution failed."


TRANSIENT = {"timeout", "connection_error", "transient_http"}


def execute(tool: Tool, arguments, attempts=None):
    tool.check(arguments)
    history = attempts if attempts is not None else []
    limit = tool.max_attempts if tool.idempotent else 1
    for number in range(1, limit + 1):
        start = time.monotonic()
        entry = {"attempt": number}
        history.append(entry)
        try:
            return _attempt(tool, arguments)
        except Exception as exc:
            code, _ = classify(exc)
            entry["error"] = code
            if code not in TRANSIENT or number == limit:
                raise
            delay = tool.initial_delay * 2 ** (number - 1)
            if isinstance(exc, HTTPError) and exc.headers:
                hint = exc.headers.get("Retry-After", "")
                if hint.isdigit():
                    delay = max(delay, int(hint))
            if delay > 30:  # Do not block the loop on a long server cooldown.
                raise
            entry["delay_seconds"] = delay
        finally:
            entry["duration_ms"] = (time.monotonic() - start) * 1000
        time.sleep(delay)
