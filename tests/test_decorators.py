def test_semantic_decorator_and_context(cache):
    calls = 0

    @cache.semantic(key=lambda question, user: question, context=lambda question, user: {"user": user})
    def answer(question, user):
        nonlocal calls
        calls += 1
        return f"answer-{user}"

    assert answer("Explain binary search", "a") == "answer-a"
    assert answer("How binary search works", "a") == "answer-a"
    assert answer("How binary search works", "b") == "answer-b"
    assert calls == 2


def test_exact_decorator(cache):
    calls = 0

    @cache.exact(key=lambda text: text)
    def run(text):
        nonlocal calls
        calls += 1
        return calls

    assert run("Explain binary search") == 1
    assert run("How binary search works") == 2
