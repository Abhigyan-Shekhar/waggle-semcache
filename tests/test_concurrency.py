import threading
import time
from concurrent.futures import ThreadPoolExecutor


def test_sync_request_coalescing(cache):
    calls = 0
    guard = threading.Lock()

    def compute():
        nonlocal calls
        with guard:
            calls += 1
        time.sleep(0.02)
        return "value"

    with ThreadPoolExecutor(max_workers=5) as pool:
        values = list(pool.map(lambda _: cache.get_or_compute("same", compute), range(5)))
    assert values == ["value"] * 5
    assert calls == 1
