"""Request-local elapsed milliseconds; queue waits overlap the reported stages."""

from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_times = ContextVar("retrieval_times", default=None)


def record(stage, seconds):
    values = _times.get()
    if values is not None:
        values[stage] = values.get(stage, 0) + seconds * 1000


def timed(stage):
    def decorate(fn):
        @wraps(fn)
        async def run(*args, **kwargs):
            if _times.get() is None:
                return await fn(*args, **kwargs)
            start = perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                record(stage, perf_counter() - start)

        return run

    return decorate


def trace_data(fn):
    @wraps(fn)
    async def run(*args, **kwargs):
        times = {"queue_wait": 0}
        token = _times.set(times)
        start = perf_counter()
        try:
            result = await fn(*args, **kwargs)
            record("total", perf_counter() - start)
            result.setdefault("metadata", {})["timings_ms"] = {
                k: round(v, 3) for k, v in times.items()
            }
            return result
        finally:
            _times.reset(token)

    return run
