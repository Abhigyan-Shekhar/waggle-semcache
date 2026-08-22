from waggle import Waggle

cache = Waggle("./cache.db")
cache.set("Explain gradient descent", "Gradient descent minimizes a loss function...", namespace="demo")
result = cache.get("  explain gradient descent  ", namespace="demo", debug=True)
print(result.hit, result.match_type, result.value)
