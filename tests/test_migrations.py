import sqlite3

import pytest

from semcache.storage import SCHEMA_VERSION, SQLiteStorage


def test_newer_schema_is_rejected(tmp_path):
    path = tmp_path / "future.db"
    storage = SQLiteStorage(path)
    del storage
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE schema_metadata SET value='999' WHERE key='schema_version'")
    with pytest.raises(RuntimeError, match="newer"):
        SQLiteStorage(path)


def test_version_one_database_adds_generation_tracking(tmp_path):
    path = tmp_path / "v1.db"
    SQLiteStorage(path)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE index_generations")
        connection.execute("UPDATE schema_metadata SET value='1' WHERE key='schema_version'")
    upgraded = SQLiteStorage(path)
    assert upgraded.index_generation("default", "model") == 0
    with sqlite3.connect(path) as connection:
        version = int(connection.execute("SELECT value FROM schema_metadata WHERE key='schema_version'").fetchone()[0])
    assert version == SCHEMA_VERSION
