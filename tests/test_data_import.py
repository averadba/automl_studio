import numpy as np
import pandas as pd
import pytest

from data import loaders
from utils.identifiers import InvalidIdentifierError, quote_ident, validate_readonly_query


def test_csv_import_and_sanitize():
    data = b"a,a, b\n1,2,3\n4,5,6\n"
    df = loaders.read_uploaded_file("x.csv", data)
    assert list(df.columns) == ["a", "a.1", "b"]  # pandas de-duplicates headers; names are stripped
    assert len(df) == 2
    raw = pd.DataFrame([[1, 2, 3]], columns=["x", "x", "bad\x00name"])
    assert list(loaders.sanitize_columns(raw).columns) == ["x", "x_1", "badname"]


def test_unsupported_file_type():
    with pytest.raises(ValueError):
        loaders.read_uploaded_file("x.txt", b"abc")


def test_parquet_roundtrip(tmp_path):
    import io
    df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    buf = io.BytesIO()
    df.to_parquet(buf)
    assert loaders.read_uploaded_file("f.parquet", buf.getvalue()).equals(df)


@pytest.mark.parametrize("sql", ["DROP TABLE x", "SELECT 1; DELETE FROM t", "select * from t; select 2",
                                 "WITH a AS (SELECT 1) DELETE FROM t", "CALL proc()"])
def test_readonly_query_rejects(sql):
    with pytest.raises(ValueError):
        validate_readonly_query(sql)


def test_readonly_query_allows_select_with_keywords_in_strings():
    q = validate_readonly_query("SELECT 'drop table' AS s, \"update\" FROM t WHERE x = 1;")
    assert q.endswith("x = 1")


def test_quote_ident_escapes():
    assert quote_ident('we"ird') == '"we""ird"'
    with pytest.raises(InvalidIdentifierError):
        quote_ident("bad\nname")


def test_select_sql_uses_binds_and_quotes():
    src = loaders.SnowflakeSource(database="DB", schema="S", table='T"x', columns=["A"], sampling="random",
                                  sample_size=10, filters=[{"column": "A", "op": ">", "value": "5; drop"}])
    sql, params = loaders.build_select_sql(src)
    assert '"T""x"' in sql and "%(f0)s" in sql and params["f0"] == "5; drop"
    assert "drop" not in sql.lower().replace('"', "")


def test_filter_operator_whitelist():
    src = loaders.SnowflakeSource(database="D", schema="S", table="T", filters=[{"column": "A", "op": "OR 1=1", "value": 1}])
    with pytest.raises(ValueError):
        loaders.build_select_sql(src)


def test_coerce_datetimes():
    df = pd.DataFrame({"d": ["2024-01-01", "2024-02-01", None], "s": ["a", "b", "c"]})
    out = loaders.coerce_datetimes(df)
    assert pd.api.types.is_datetime64_any_dtype(out["d"]) and out["s"].dtype == object
