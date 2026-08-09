import pytest

from semcache.serialization import SerializationError


def test_json_round_trip(cache):
    value = {"items": [1, "two", None, True]}
    cache.set("structured", value)
    assert cache.get("structured").value == value


def test_executable_objects_are_rejected(cache):
    with pytest.raises(SerializationError):
        cache.set("unsafe", lambda: None)
