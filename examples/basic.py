from semcache import SemanticCache

cache = SemanticCache("./cache.db")
cache.set("Explain gradient descent", "Gradient descent minimizes a loss function...", namespace="demo")
result = cache.get("Can you explain gradient descent?", namespace="demo", debug=True)
print(result.hit, result.match_type, result.value)
