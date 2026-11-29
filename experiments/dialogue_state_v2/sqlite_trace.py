"""Capture committed row events in an isolated SQLite evaluation fixture."""

from dataclasses import dataclass
import json
import sqlite3


_JOURNAL = "dst2_evaluator_row_writes"


@dataclass(frozen=True)
class RowWrite:
    table: str
    operation: str
    before: dict | None
    after: dict | None


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _literal(name):
    return "'" + name.replace("'", "''") + "'"


def _row_expression(alias, columns):
    pairs = [f"{_literal(name)}, {alias}.{_identifier(name)}" for name in columns]
    return f"json_object({', '.join(pairs)})"


def install_write_trace(db: sqlite3.Connection):
    """Instrument all application tables once, after fixture initialization.

    Persistent triggers see new connections and follow the application's transaction.
    Even a same-value UPDATE creates a row event. A rolled-back write leaves none.
    """
    tables = db.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT GLOB 'sqlite_*' ORDER BY name"
    ).fetchall()
    with db:
        db.execute("SAVEPOINT dst2_trace_install")
        db.execute(f"CREATE TABLE {_JOURNAL} (id INTEGER PRIMARY KEY, table_name TEXT NOT NULL, "
                   "operation TEXT NOT NULL, before_json TEXT, after_json TEXT)")
        for (table,) in tables:
            columns = [row[1] for row in db.execute(f"PRAGMA table_xinfo({_identifier(table)})")]
            for operation in ("INSERT", "UPDATE", "DELETE"):
                before = "NULL" if operation == "INSERT" else _row_expression("OLD", columns)
                after = "NULL" if operation == "DELETE" else _row_expression("NEW", columns)
                trigger_name = _identifier(f"{_JOURNAL}_{table}_{operation}")
                db.execute(f"CREATE TRIGGER {trigger_name} AFTER {operation} ON {_identifier(table)} "
                           f"BEGIN INSERT INTO {_JOURNAL}(table_name,operation,before_json,after_json) "
                           f"VALUES ({_literal(table)}, {_literal(operation)}, {before}, {after}); END")
        db.execute("RELEASE dst2_trace_install")


def write_checkpoint(db: sqlite3.Connection) -> int:
    return db.execute(f"SELECT COALESCE(MAX(id), 0) FROM {_JOURNAL}").fetchone()[0]


def writes_since(db: sqlite3.Connection, checkpoint: int) -> tuple[RowWrite, ...]:
    rows = db.execute(f"SELECT table_name,operation,before_json,after_json FROM {_JOURNAL} "
                      "WHERE id>? ORDER BY id", (checkpoint,))
    return tuple(
        RowWrite(table, operation, json.loads(before) if before is not None else None,
                 json.loads(after) if after is not None else None)
        for table, operation, before, after in rows
    )
