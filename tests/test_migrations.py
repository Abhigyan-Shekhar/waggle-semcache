import sqlite3

import pytest

from semcache.storage import SQLiteStorage


def test_newer_schema_is_rejected(tmp_path):
    path = tmp_path / "future.db"
    storage = SQLiteStorage(path)
    del storage
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE schema_metadata SET value='999' WHERE key='schema_version'")
    with pytest.raises(RuntimeError, match="newer"):
        SQLiteStorage(path)
