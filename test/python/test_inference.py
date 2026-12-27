"""End-to-end tests: python3 test_inference.py path/to/ai_enrich.duckdb_extension

Needs the duckdb package matching the build, plus gguf and numpy.
"""

import os
import sys
import tempfile
import threading
import time

import duckdb

from make_tiny_model import write

extension = os.path.abspath(sys.argv[1])
model = os.path.join(tempfile.mkdtemp(), "tiny.gguf")
write(model)
os.environ["AI_ENRICH_MODEL_PATH"] = model

con = duckdb.connect(config={"allow_unsigned_extensions": True})
con.execute(f"LOAD '{extension}'")
QUERY = "SELECT ai_enrich(c, '[\"kind\",\"website\"]') FROM t"


def table(expression, rows):
    con.execute(f"CREATE OR REPLACE TABLE t AS SELECT {expression} AS c FROM range({rows}) r(i)")


def fails(sql, text):
    try:
        con.execute(sql).fetchall()
    except duckdb.Error as error:
        assert text in str(error), error
        return
    raise AssertionError("expected an error from " + sql)


table("'Acme'", 3)
rows = con.execute(QUERY).fetchall()
assert len(rows) == 3 and set(rows[0][0]) == {"kind", "website"}, rows
assert rows[0] == rows[1] == rows[2], rows
print("ok: inference, identical inputs")

con.execute("SET threads = 4")
table("'company ' || (i % 3)", 300000)
distinct = con.execute(f"SELECT count(DISTINCT (c, e)) FROM (SELECT c, ai_enrich(c, '[\"kind\"]') e FROM t)").fetchone()
assert distinct[0] == 3, distinct
print("ok: one answer per input across workers")
con.execute("SET threads = 1")

# The tiny model uses about one token per character.
con.execute("SET ai_enrich_context_size = 2048")
table("CASE WHEN i = 1 THEN repeat('x ', 1500) ELSE 'Acme' END", 3)
fails(QUERY, "inference failed")
print("ok: a failed row stops the query by default")

con.execute("SET ai_enrich_on_error = 'null'")
con.execute("CALL enable_logging(level = 'warning')")
rows = [r[0] for r in con.execute(QUERY).fetchall()]
assert rows[1] is None and rows[0] is not None and rows[2] is not None, rows
logged = con.execute("SELECT message FROM duckdb_logs WHERE message LIKE 'ai_enrich%'").fetchall()
assert logged and "context size" in logged[0][0], logged
print("ok: bad row is NULL and logged")

con.execute("SET ai_enrich_on_error = 'error'")
fails(QUERY, "inference failed")
print("ok: strict mode can be restored")

con.execute("SET ai_enrich_context_size = 4096")
assert con.execute(QUERY).fetchall()[1][0] is not None
print("ok: context size setting")

table("'row ' || i", 1000000)
timer = threading.Timer(1.0, con.interrupt)
timer.start()
started = time.time()
fails(QUERY, "INTERRUPT")
assert time.time() - started < 15
print("ok: cancellation")
