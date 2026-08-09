import asyncio


def test_async_request_coalescing(cache):
    async def scenario():
        calls = 0

        async def compute():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            return "done"

        values = await asyncio.gather(*(cache.aget_or_compute("same", compute) for _ in range(5)))
        assert values == ["done"] * 5
        assert calls == 1

    asyncio.run(scenario())


def test_async_decorator(cache):
    async def scenario():
        calls = 0

        @cache.exact(key=lambda text: text)
        async def run(text):
            nonlocal calls
            calls += 1
            return calls

        assert await run("x") == 1
        assert await run("x") == 1

    asyncio.run(scenario())
