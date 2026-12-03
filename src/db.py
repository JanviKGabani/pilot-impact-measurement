"""DuckDB helpers: build the database from CSVs and run named SQL queries from the sql/ folder."""
from __future__ import annotations

import re

import duckdb
import pandas as pd

from . import config as C


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(C.DB_PATH), read_only=read_only)


def build_database() -> None:
    """(Re)create all tables and views from the simulated CSVs."""
    sql = (C.SQL_DIR / "01_load.sql").read_text().replace("{{SIM_DIR}}", C.SIM_DIR.as_posix())
    with connect() as con:
        con.execute(sql)


def load_named_queries(filename: str) -> dict[str, str]:
    """Split a .sql file into {name: query} using '-- name: <key>' markers."""
    text = (C.SQL_DIR / filename).read_text()
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    # parts = [preamble, name1, body1, name2, body2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def query(sql: str) -> pd.DataFrame:
    with connect(read_only=True) as con:
        return con.execute(sql).df()


def run_named(filename: str, name: str) -> pd.DataFrame:
    return query(load_named_queries(filename)[name])
