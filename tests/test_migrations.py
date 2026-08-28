import sqlite3

import pytest
from conftest import DeterministicEmbeddings

from waggle import Waggle
from waggle.storage import SCHEMA_VERSION, SQLiteStorage


def test_newer_schema_is_rejected(tmp_path):
    path = tmp_path / "future.db"
    storage = SQLiteStorage(path)
    del storage
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE schema_metadata SET value='999' WHERE key='schema_version'")
    with pytest.raises(RuntimeError, match="newer"):
        SQLiteStorage(path)


def test_old_database_adds_generation_tracking_and_invariant_hash(tmp_path):
    path = tmp_path / "v1.db"
    Waggle(path, embedding_provider=DeterministicEmbeddings()).set("existing", "value")
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE index_generations")
        connection.execute("ALTER TABLE cache_entries DROP COLUMN invariant_hash")
        connection.execute("UPDATE schema_metadata SET value='1' WHERE key='schema_version'")
    upgraded = SQLiteStorage(path)
    assert upgraded.index_generation("default", "model") == 0
    with sqlite3.connect(path) as connection:
        version = int(connection.execute("SELECT value FROM schema_metadata WHERE key='schema_version'").fetchone()[0])
        columns = {row[1] for row in connection.execute("PRAGMA table_info(cache_entries)")}
    assert version == SCHEMA_VERSION
    assert "invariant_hash" in columns
    assert "context_json" in columns
    assert "invariant_json" in columns
    with sqlite3.connect(path) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "cache_audit" in tables
    assert Waggle(path, embedding_provider=DeterministicEmbeddings()).get("existing").value == "value"
