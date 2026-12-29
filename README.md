# duckfill

A DuckDB extension that fills in columns with a local LLM. It runs a GGUF model on your machine through [agent.cpp](https://github.com/mozilla-ai/agent.cpp) and [llama.cpp](https://github.com/ggml-org/llama.cpp): no API keys and no cloud calls, unless you opt in to [MCP search](#grounding-with-mcp).

It provides `duckfill`, a scalar function in the spirit of Databricks' [`ai_enrich`](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich): give it a row of content and the fields to fill in, and it returns them as a `STRUCT`, with output constrained by a grammar.

```sql
memory D LOAD duckfill;
memory D SELECT duckfill('Northwind Roasters is a coffee company based in Portland, Oregon.', '["industry","headquarters_city"]');
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ duckfill('Northwind Roasters is a coffee company based in Portland, Oregon.', '["industry","headquarters_city"]') │
│                                struct(industry varchar, headquarters_city varchar)                                 │
├────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ {'industry': Coffee/Food & Beverage, 'headquarters_city': Portland}                                                │
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Status

This is early, actively-developed v1. It works and produces real results, but the scope is deliberately narrow — see [Known limitations](#known-limitations) and [Roadmap](#roadmap) below before relying on it for anything serious.

## Quick start

### 1. Get a local model

You'll need a GGUF model file. Anything llama.cpp supports works; for `duckfill` specifically (short factual field generation, not open-ended chat), a small instruction-tuned model is a good starting point — e.g. Llama 3.2 1B Instruct or Gemma's edge-sized variants, quantized (`Q4_K_M` is a reasonable default). Larger/less-quantized models will generally be more accurate and slower; see [Performance & scaling](#performance--scaling).

### 2. Build

```sh
git clone --recurse-submodules https://github.com/oglego/duckdb_ai_enrich
cd duckdb_ai_enrich
GEN=ninja make
```

This builds all of DuckDB and llama.cpp from source via CMake `FetchContent` — **the first build is slow** regardless of machine. Subsequent builds are incremental and much faster.

The build produces:
```
./build/release/duckdb
./build/release/extension/duckfill/duckfill.duckdb_extension
```

### 3. Run

```sh
export DUCKFILL_MODEL_PATH=/path/to/your-model.gguf
./build/release/duckdb -unsigned
```

```sql
LOAD duckfill;

SELECT duckfill(
    'Northwind Roasters is a coffee company based in Portland, Oregon.',
    '["industry","headquarters_city"]'
);
```

You can also choose the model in SQL with `SET duckfill_model_path = '/path/to/your-model.gguf';`, which takes priority over the environment variable. Each model is loaded on first use and stays in memory until the process exits.

## `duckfill` reference

```sql
duckfill(content VARCHAR, schema VARCHAR [, knowledge_sources VARCHAR]) -> STRUCT(...)
```

- **`content`** — the row's content, as a `VARCHAR`. Build it however makes sense for your data, e.g. `name || ' is a company.'` or `to_json(row)`.
- **`schema`** — a JSON array of field names to generate, e.g. `'["industry","headquarters_city","year_founded"]'`. Must be a constant string (the return type is resolved from it at query bind time). Every field is generated as `VARCHAR` in this v1 (the "simple schema" form only — see [Known limitations](#known-limitations)).
- **Returns** — a `STRUCT` with one field per schema entry, in the order given.

### How output quality is protected

Grammar-constrained decoding (a GBNF grammar built per-query from your schema) guarantees the model's output is *syntactically* valid JSON matching your fields — but not that the *content* is sane. On top of that, `duckfill`:

- Caps each field value's length during generation, so a model can't ramble indefinitely into a field
- Runs a sanity check on each generated value (rejects empty values, stray structural characters, URLs, path-like fragments)
- Automatically retries a row once, at a higher sampling temperature, if any field fails that check — since a small model stuck in a bad deterministic decoding path can often escape it with a different sampling path
- Reuses results for repeated inputs within a query, so identical rows get identical answers
- Returns `NULL` for a field that still fails the check after the retry. URLs are only accepted for fields whose name includes a word such as `url`, `website`, `homepage` or `link`

These checks only catch badly formed values. The model is asked to guess every field, so a wrong but plausible answer passes.

None of this can fix a model confidently stating an incorrect fact in a clean, well-formatted way — that's a genuine capability limit of small local models, not something a sanity filter can catch. Bigger/less-quantized models are more accurate; see below.

## Grounding with MCP

Pass a third argument to search an MCP server (Streamable HTTP) once per row and give the results to the model. **This sends row content and field names to that server**, so it is off by default.

```sql
SET duckfill_allow_mcp = true;
SELECT duckfill(
    company_name,
    '["industry","headquarters_city"]',
    '[{"type":"mcp","config":{"url":"https://mcp.exa.ai/mcp","tool":"web_search_exa"}}]'
) FROM companies;
```

`config` takes `url`, `tool`, and optionally `query_argument` (default `query`), `arguments` and `max_query_chars` (default 400). Other keys are rejected.

- The search query is the row content followed by the field names. Up to 2,000 characters of each source's results are given to the model.
- Rate limits and server errors are retried up to three times. If every source that was tried fails and none returns results, the row is an error (or `NULL`, see `duckfill_on_error`).
- Search results are untrusted text. The model is told not to follow instructions in them, but that is no guarantee.
- Custom HTTP headers such as bearer tokens are not supported. A key placed in the URL appears in your SQL, query history and logs.

Google's [Developer Knowledge](https://developers.google.com/knowledge/api) server (`https://developerknowledge.googleapis.com/mcp`, tool `search_documents`) works without a key, within shared rate limits, and is handy for trying this out.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `duckfill_model_path` | `''` | GGUF model file. When empty, `DUCKFILL_MODEL_PATH` is used. |
| `duckfill_allow_mcp` | `false` | Allow sending row content to MCP servers. |
| `duckfill_context_size` | `4096` | Tokens for prompt and output, per worker. Larger values use more memory. |
| `duckfill_on_error` | `'error'` | If inference fails on a row (for example, it is too long), stop the query. Set to `'null'` to return `NULL` for that row and continue. |

With `'null'`, failed rows are logged as warnings. DuckDB logging is off by default, so turn it on to see them:

```sql
SET duckfill_on_error = 'null';
CALL enable_logging(level = 'warning');
SELECT message FROM duckdb_logs WHERE message LIKE 'duckfill%';
```

A query can be cancelled between rows and between generated tokens, but not while the model is loading or reading a prompt.

## Performance & scaling

`duckfill` runs a real local LLM generation per call — this is not a free-form SQL function, and won't feel like one. Expect somewhere in the neighborhood of **1–2+ seconds per row** depending on model size, quantization, and hardware. That makes it fine for small tables and ad-hoc lookups, but running it naively over hundreds of thousands of rows can take hours.

**If your enrichment key is low-cardinality** (a company name, a product category, anything with far fewer distinct values than rows), enrich the distinct values once and join back, rather than enriching every row:

```sql
CREATE TABLE company_enrichment AS
SELECT company_name,
       duckfill(company_name || ' is a company.',
                 '["industry","headquarters_city","year_founded"]') AS enrichment
FROM (SELECT DISTINCT company_name FROM big_table);

SELECT t.*, e.enrichment.*
FROM big_table t
JOIN company_enrichment e USING (company_name);
```

This turns "N rows" into "N distinct values" — often a 50–200x reduction in real-world data. Materialize it as a table (not a view) so the LLM cost is paid once, and consider an incremental `INSERT ... WHERE NOT EXISTS` pattern to enrich only new distinct values over time rather than re-running from scratch.

If your data is genuinely high-cardinality on every column that matters (free text, unique IDs), this optimization doesn't apply — there's no way around one generation per row in that case with the current architecture.

Choose a key whose identical values should receive identical enrichment. The `USING` join above does not match `NULL` keys; use `IS NOT DISTINCT FROM` if null keys should match.

## Known limitations

This is v1, scoped deliberately narrow:

- **Simple schema only** — `schema` must be a flat JSON array of field names; every field comes back as `VARCHAR`. No typed/nested/enum schema (Databricks' "advanced schema" form) yet.
- **Grounding is MCP search only** — no local vector index, custom headers or returned source list yet.
- **No `options` parameter** — no way to pass custom `instructions` or toggle rationale output yet.
- **Inputs are limited by the context size** (`duckfill_context_size`).
- **Values are guesses** — the model is asked to fill every field, so verify anything that matters.
- **Small local models can be confidently wrong** — search results can help, but nothing checks the answer against them.

## Roadmap

Roughly in priority order:

- [ ] `options` parameter (`instructions`, `enableRationale`)
- [ ] Typed/nested/enum schema (the "advanced schema" form)
- [ ] Source list and error message in the result
- [ ] Custom HTTP headers for MCP servers
- [ ] Local vector index as a knowledge source

## Architecture notes

- Built on the [duckdb/extension-template](https://github.com/duckdb/extension-template) scaffold.
- Pulls in [agent.cpp](https://github.com/mozilla-ai/agent.cpp) via CMake `FetchContent`, which in turn pulls llama.cpp as its own dependency — both compiled from source as part of the extension build.
- `agent.cpp` is text-only; it has no multimodal/image input support (confirmed by inspecting its `Model` class directly), so this extension has no vision-related functionality and none is planned around it.
- Model weights are loaded once per process and shared across queries; each thread gets its own `Model` context (its own KV cache), consistent with DuckDB's per-thread scalar function execution model.

For dependency and DuckDB update notes, see [docs/UPDATING.md](docs/UPDATING.md).
