# duckdb_ai_enrich

🚧 WORK IN PROGRESS 🚧

A DuckDB extension that brings local, LLM-powered per-row data enrichment to SQL — no API keys, no cloud calls, no data leaving your machine. Powered by [agent.cpp](https://github.com/mozilla-ai/agent.cpp) and [llama.cpp](https://github.com/ggml-org/llama.cpp) running a GGUF model of your choice.

It implements `ai_enrich`, a scalar function in the spirit of Databricks' [`ai_enrich`](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich) — given a row of content and a schema of fields to fill in, it runs a local model to generate those fields, grammar-constrained to valid structured output.

```sql
memory D LOAD ai_enrich;
memory D SELECT ai_enrich('Northwind Roasters is a coffee company based in Portland, Oregon.', '["industry","headquarters_city"]');
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ ai_enrich('Northwind Roasters is a coffee company based in Portland, Oregon.', '["industry","headquarters_city"]') │
│                                struct(industry varchar, headquarters_city varchar)                                 │
├────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ {'industry': Coffee/Food & Beverage, 'headquarters_city': Portland}                                                │
└────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Status

This is early, actively-developed v1. It works and produces real results, but the scope is deliberately narrow — see [Known limitations](#known-limitations) and [Roadmap](#roadmap) below before relying on it for anything serious.

## Quick start

### 1. Get a local model

You'll need a GGUF model file. Anything llama.cpp supports works; for `ai_enrich` specifically (short factual field generation, not open-ended chat), a small instruction-tuned model is a good starting point — e.g. Llama 3.2 1B Instruct or Gemma's edge-sized variants, quantized (`Q4_K_M` is a reasonable default). Larger/less-quantized models will generally be more accurate and slower; see [Performance & scaling](#performance--scaling).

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
./build/release/extension/ai_enrich/ai_enrich.duckdb_extension
```

### 3. Run

```sh
export AI_ENRICH_MODEL_PATH=/path/to/your-model.gguf
./build/release/duckdb -unsigned
```

```sql
LOAD ai_enrich;

SELECT ai_enrich(
    'Northwind Roasters is a coffee company based in Portland, Oregon.',
    '["industry","headquarters_city"]'
);
```

`AI_ENRICH_MODEL_PATH` is a temporary placeholder for model configuration until it's wired up as a proper DuckDB `SET` setting — see [Roadmap](#roadmap). The model is loaded lazily, once per process, the first time `ai_enrich` is called.

## `ai_enrich` reference

```sql
ai_enrich(content VARCHAR, schema VARCHAR) -> STRUCT(...)
```

- **`content`** — the row's content, as a `VARCHAR`. Build it however makes sense for your data, e.g. `name || ' is a company.'` or `to_json(row)`.
- **`schema`** — a JSON array of field names to generate, e.g. `'["industry","headquarters_city","year_founded"]'`. Must be a constant string (the return type is resolved from it at query bind time). Every field is generated as `VARCHAR` in this v1 (the "simple schema" form only — see [Known limitations](#known-limitations)).
- **Returns** — a `STRUCT` with one field per schema entry, in the order given.

### How output quality is protected

Grammar-constrained decoding (a GBNF grammar built per-query from your schema) guarantees the model's output is *syntactically* valid JSON matching your fields — but not that the *content* is sane. On top of that, `ai_enrich`:

- Caps each field value's length during generation, so a model can't ramble indefinitely into a field
- Runs a sanity check on each generated value (rejects empty values, stray structural characters, URLs, path-like fragments)
- Automatically retries a row once, at a higher sampling temperature, if any field fails that check — since a small model stuck in a bad deterministic decoding path can often escape it with a different sampling path
- Reuses results for repeated inputs within a query, so identical rows get identical answers
- Returns `NULL` for a field that still fails the check after the retry. URLs are only accepted for fields whose name includes a word such as `url`, `website`, `homepage` or `link`

These checks only catch badly formed values. The model is asked to guess every field, so a wrong but plausible answer passes.

None of this can fix a model confidently stating an incorrect fact in a clean, well-formatted way — that's a genuine capability limit of small local models, not something a sanity filter can catch. Bigger/less-quantized models are more accurate; see below.

## Grounding with MCP (experimental)

Pass a third argument to search an MCP server (Streamable HTTP) once per row and give the results to the model. **This sends row content and field names to that server**, so it is off by default.

```sql
SET ai_enrich_allow_mcp = true;
SELECT ai_enrich(
    company_name,
    '["industry","headquarters_city"]',
    '[{"type":"mcp","config":{"url":"https://mcp.exa.ai/mcp","tool":"web_search_exa"}}]'
) FROM companies;
```

`config` takes `url`, `tool`, and optionally `query_argument`, `arguments` and `max_query_chars`. Custom HTTP headers (such as bearer tokens) are not supported yet. A key placed in the URL will appear in your SQL, query history and logs. Building now requires OpenSSL.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `ai_enrich_context_size` | `4096` | Tokens for prompt and output, per worker. Larger values use more memory. |
| `ai_enrich_on_error` | `'error'` | If inference fails on a row (for example, it is too long), stop the query. Set to `'null'` to return `NULL` for that row and continue. |

With `'null'`, failed rows are logged as warnings. DuckDB logging is off by default, so turn it on to see them:

```sql
SET ai_enrich_on_error = 'null';
CALL enable_logging(level = 'warning');
SELECT message FROM duckdb_logs WHERE message LIKE 'ai_enrich%';
```

A query can be cancelled between rows and between generated tokens, but not while the model is loading or reading a prompt.

## Performance & scaling

`ai_enrich` runs a real local LLM generation per call — this is not a free-form SQL function, and won't feel like one. Expect somewhere in the neighborhood of **1–2+ seconds per row** depending on model size, quantization, and hardware. That makes it fine for small tables and ad-hoc lookups, but running it naively over hundreds of thousands of rows can take hours.

**If your enrichment key is low-cardinality** (a company name, a product category, anything with far fewer distinct values than rows), enrich the distinct values once and join back, rather than enriching every row:

```sql
CREATE TABLE company_enrichment AS
SELECT company_name,
       ai_enrich(company_name || ' is a company.',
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
- **No grounding** — the model reasons only from `content` and its own training knowledge. No `knowledge_sources` (web search, vector index lookup) yet.
- **No `options` parameter** — no way to pass custom `instructions` or toggle rationale output yet.
- **`AI_ENRICH_MODEL_PATH` is an env var**, not a proper extension setting.
- **Single model path is process-wide** — the first model loaded via `AI_ENRICH_MODEL_PATH` is shared for the life of the process; there's no per-query model override.
- **Inputs are limited by the context size** (`ai_enrich_context_size`).
- **Values are guesses** — the model is asked to fill every field, so verify anything that matters.
- **Small local models can be confidently wrong** — no fact-checking or grounding exists yet to catch this class of error.

## Roadmap

Roughly in priority order:

- [ ] `options` parameter (`instructions`, `enableRationale`)
- [ ] Typed/nested/enum schema (the "advanced schema" form)
- [ ] `AI_ENRICH_MODEL_PATH` → a real `SET ai_enrich_model_path` extension setting
- [ ] `knowledge_sources` (grounding via web search / local vector index)

## Architecture notes

- Built on the [duckdb/extension-template](https://github.com/duckdb/extension-template) scaffold.
- Pulls in [agent.cpp](https://github.com/mozilla-ai/agent.cpp) via CMake `FetchContent`, which in turn pulls llama.cpp as its own dependency — both compiled from source as part of the extension build.
- `agent.cpp` is text-only; it has no multimodal/image input support (confirmed by inspecting its `Model` class directly), so this extension has no vision-related functionality and none is planned around it.
- Model weights are loaded once per process and shared across queries; each thread gets its own `Model` context (its own KV cache), consistent with DuckDB's per-thread scalar function execution model.

For dependency and DuckDB update notes, see [docs/UPDATING.md](docs/UPDATING.md).
