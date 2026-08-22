import multiprocessing
import os
import time
from contextlib import suppress

from semcache import SemanticCache


def _worker(path, counter, start, output):
    cache = SemanticCache(
        path,
        cross_process_singleflight=True,
        lease_ttl=0.15,
        lease_poll_interval=0.01,
    )
    start.wait()

    def compute():
        with counter.get_lock():
            counter.value += 1
        time.sleep(0.35)
        return "shared-value"

    output.put(cache.get_or_compute("same request", compute))


def _eviction_worker(path, prefix, start, output):
    cache = SemanticCache(path, max_entries=20)
    start.wait()
    try:
        for index in range(25):
            cache.set(f"{prefix}-{index}", index)
        output.put(None)
    except Exception as exc:  # pragma: no cover - reported to the parent process
        output.put(repr(exc))


def _crash_with_lease(path, acquired):
    cache = SemanticCache(path)
    assert cache.storage.try_acquire_lease("crash-key", "crashed-owner", 0.1)
    acquired.set()
    os._exit(0)


def test_cross_process_singleflight_runs_one_computation(tmp_path):
    context = multiprocessing.get_context("spawn")
    counter = context.Value("i", 0)
    start = context.Event()
    output = context.Queue()
    path = str(tmp_path / "shared.db")
    processes = [context.Process(target=_worker, args=(path, counter, start, output)) for _ in range(4)]

    for process in processes:
        process.start()
    start.set()
    values = [output.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)

    assert values == ["shared-value"] * 4
    assert counter.value == 1
    assert all(process.exitcode == 0 for process in processes)


def test_expired_lease_can_be_taken_over(tmp_path):
    cache = SemanticCache(tmp_path / "lease.db")
    assert cache.storage.try_acquire_lease("key", "owner-a", 0.03)
    assert not cache.storage.try_acquire_lease("key", "owner-b", 0.03)

    time.sleep(0.05)

    assert cache.storage.try_acquire_lease("key", "owner-b", 0.03)
    cache.storage.release_lease("key", "owner-b")


def test_lease_recovers_after_owner_process_crashes(tmp_path):
    context = multiprocessing.get_context("spawn")
    path = str(tmp_path / "crash.db")
    acquired = context.Event()
    process = context.Process(target=_crash_with_lease, args=(path, acquired))
    process.start()
    assert acquired.wait(timeout=5)
    process.join(timeout=5)

    time.sleep(0.12)
    cache = SemanticCache(path)
    assert cache.storage.try_acquire_lease("crash-key", "new-owner", 1.0)


def test_storage_budget_holds_under_concurrent_process_writers(tmp_path):
    context = multiprocessing.get_context("spawn")
    path = str(tmp_path / "bounded.db")
    start = context.Event()
    output = context.Queue()
    processes = [context.Process(target=_eviction_worker, args=(path, index, start, output)) for index in range(4)]
    for process in processes:
        process.start()
    start.set()
    errors = [output.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)

    cache = SemanticCache(path, max_entries=20)
    assert errors == [None] * 4
    assert cache.stats()["entries"] <= 20
    assert all(process.exitcode == 0 for process in processes)


def test_failed_compute_releases_lease(tmp_path):
    cache = SemanticCache(
        tmp_path / "failure.db",
        cross_process_singleflight=True,
        lease_poll_interval=0.01,
    )

    def fail():
        raise RuntimeError("boom")

    with suppress(RuntimeError):
        cache.get_or_compute("key", fail)

    assert cache.get_or_compute("key", lambda: "recovered") == "recovered"
