"""Time this thread spent waiting to be let in (a busy or unreachable service, a
queue in front of one). It is not the question's own time, so the run's wall
clock guard leaves it out."""
import threading

_local = threading.local()


def add(seconds: float) -> None:
    _local.seconds = total() + seconds


def total() -> float:
    return getattr(_local, "seconds", 0.0)
