#define DUCKDB_EXTENSION_MAIN

#include "ai_enrich_extension.hpp"
#include "ai_enrich_utils.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/logging/logger.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "yyjson.hpp"

// agent.cpp: local LLM agent runtime (see CMakeLists.txt)
#include "agent.h"
#include "error.h"
#include "model.h"
#include "llama.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace duckdb {

using namespace duckdb_yyjson;

// Setting names, and the bounds for the context window (prompt plus generated output).
static constexpr const char *CONTEXT_SIZE_SETTING = "ai_enrich_context_size";
static constexpr const char *ON_ERROR_SETTING = "ai_enrich_on_error";
static constexpr int64_t DEFAULT_CONTEXT_SIZE = 4096;
static constexpr int64_t MIN_CONTEXT_SIZE = 256;
static constexpr int64_t MAX_CONTEXT_SIZE = 131072;
// Distinct inputs remembered per query.
static constexpr idx_t MAX_CACHE_ENTRIES = 4096;
// The first attempt is greedy; the retry samples to escape greedy failures.
static constexpr float RETRY_TEMPERATURE = 0.7F;

using JsonDoc = unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

static JsonDoc ReadJson(const string &json) {
	return JsonDoc(yyjson_read(json.data(), json.size(), 0), yyjson_doc_free);
}

//===--------------------------------------------------------------------===//
// Bind
//===--------------------------------------------------------------------===//
struct AIEnrichBindData : public FunctionData {
	explicit AIEnrichBindData(vector<string> field_names_p) : field_names(std::move(field_names_p)) {
	}

	vector<string> field_names;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<AIEnrichBindData>(field_names);
	}

	bool Equals(const FunctionData &other) const override {
		return field_names == other.Cast<AIEnrichBindData>().field_names;
	}
};

// Parses a flat JSON array of field names.
static vector<string> ParseSchema(const string &schema_json) {
	auto doc = ReadJson(schema_json);
	auto root = yyjson_doc_get_root(doc.get());
	if (!yyjson_is_arr(root)) {
		throw InvalidInputException("ai_enrich: schema must be a JSON array of field names");
	}

	vector<string> fields;
	size_t index, max;
	yyjson_val *value;
	yyjson_arr_foreach(root, index, max, value) {
		if (!yyjson_is_str(value) || yyjson_get_len(value) == 0) {
			throw InvalidInputException("ai_enrich: schema fields must be non-empty strings");
		}
		string field(yyjson_get_str(value), yyjson_get_len(value));
		for (unsigned char c : field) {
			if (c < 0x20 || c == 0x7f) {
				throw InvalidInputException("ai_enrich: schema fields cannot contain control characters");
			}
		}
		fields.push_back(std::move(field));
	}
	if (fields.empty()) {
		throw InvalidInputException("ai_enrich: schema array must contain at least one field name");
	}
	if (ai_enrich::HasDuplicateNames(fields)) {
		throw InvalidInputException("ai_enrich: schema field names must be unique (case-insensitive)");
	}
	return fields;
}

// The STRUCT return type comes from the constant schema argument.
static unique_ptr<FunctionData> AIEnrichBind(ClientContext &context, ScalarFunction &bound_function,
                                             vector<unique_ptr<Expression>> &arguments) {
	if (!arguments[1]->IsFoldable()) {
		throw BinderException("ai_enrich: the 'schema' argument must be a constant string literal");
	}
	auto schema = ExpressionExecutor::EvaluateScalar(context, *arguments[1]);
	if (schema.IsNull()) {
		throw BinderException("ai_enrich: 'schema' cannot be NULL");
	}
	auto field_names = ParseSchema(schema.ToString());

	child_list_t<LogicalType> children;
	for (auto &field : field_names) {
		children.emplace_back(field, LogicalType::VARCHAR);
	}
	bound_function.SetReturnType(LogicalType::STRUCT(std::move(children)));
	return make_uniq<AIEnrichBindData>(std::move(field_names));
}

//===--------------------------------------------------------------------===//
// Prompt
//===--------------------------------------------------------------------===//
static string BuildInstructions(const vector<string> &field_names) {
	return "You are a data enrichment assistant. Given a row of input data, infer the value of each of the "
	       "following fields using your own knowledge: " +
	       StringUtil::Join(field_names, ", ") +
	       ". Give your best estimate for every field rather than leaving it blank, but do not fabricate "
	       "implausible specifics - if you are unsure, provide a reasonable general answer.";
}

//===--------------------------------------------------------------------===//
// Model setup
//===--------------------------------------------------------------------===//
// Weights are loaded once per process and shared; each worker has its own context.
// TODO: replace AI_ENRICH_MODEL_PATH with an extension setting.
static std::shared_ptr<agent_cpp::ModelWeights> GetSharedModelWeights() {
	static std::mutex weights_mutex;
	static std::shared_ptr<agent_cpp::ModelWeights> weights;

	std::lock_guard<std::mutex> lock(weights_mutex);
	if (weights) {
		return weights;
	}

	// Silence llama.cpp's process-wide diagnostic output.
	llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

	const char *path = std::getenv("AI_ENRICH_MODEL_PATH");
	if (!path || !*path) {
		throw InvalidInputException(
		    "ai_enrich: no local model configured. Set the AI_ENRICH_MODEL_PATH environment variable to "
		    "a local GGUF model file before calling ai_enrich.");
	}
	try {
		weights = agent_cpp::ModelWeights::create(path);
	} catch (const agent_cpp::ModelError &e) {
		throw IOException("ai_enrich: failed to load model from '%s': %s", path, e.what());
	}
	return weights;
}

static agent_cpp::Agent CreateAgent(const agent_cpp::ModelConfig &config, const string &instructions) {
	try {
		auto model = agent_cpp::Model::create_with_weights(GetSharedModelWeights(), config);
		return agent_cpp::Agent(std::move(model), {}, {}, instructions);
	} catch (const agent_cpp::ModelError &e) {
		throw IOException("ai_enrich: failed to initialize model context: %s", e.what());
	}
}

// Results shared by all workers of a query, so identical inputs get identical answers.
struct AIEnrichCache : public ClientContextState {
	std::mutex lock;
	std::unordered_map<string, vector<string>> entries;

	bool Find(const string &key, vector<string> &values) {
		std::lock_guard<std::mutex> guard(lock);
		auto entry = entries.find(key);
		if (entry == entries.end()) {
			return false;
		}
		values = entry->second;
		return true;
	}

	// If another worker got there first, its answer replaces ours.
	void Store(const string &key, vector<string> &values) {
		std::lock_guard<std::mutex> guard(lock);
		if (entries.size() >= MAX_CACHE_ENTRIES) {
			entries.clear();
		}
		values = entries.emplace(key, values).first->second;
	}

	void QueryEnd() override {
		std::lock_guard<std::mutex> guard(lock);
		entries.clear();
	}
};

struct AIEnrichLocalState : public FunctionLocalState {
	agent_cpp::ModelConfig config;
	bool null_on_error = false;
	// Everything besides the row content that affects the answer.
	string cache_prefix;
	string instructions;
	// Created on first use: most queries never need the retry context.
	unique_ptr<agent_cpp::Agent> agent;
	unique_ptr<agent_cpp::Agent> retry_agent;
};

static Value GetSetting(ClientContext &context, const char *name) {
	Value value;
	context.TryGetCurrentSetting(name, value);
	return value;
}

static unique_ptr<FunctionLocalState> AIEnrichInitLocalState(ExpressionState &state, const BoundFunctionExpression &,
                                                             FunctionData *bind_data) {
	auto &field_names = bind_data->Cast<AIEnrichBindData>().field_names;

	// Divide cores across DuckDB workers to avoid oversubscribing the host.
	auto workers = MaxValue<int32_t>(1, TaskScheduler::GetScheduler(state.GetContext()).NumberOfThreads());
	auto threads = MaxValue<int>(1, static_cast<int>(std::thread::hardware_concurrency()) / workers);

	auto result = make_uniq<AIEnrichLocalState>();
	result->config.grammar = ai_enrich::BuildGrammar(field_names);
	result->config.temp = 0.0F;
	auto &context = state.GetContext();
	result->config.n_ctx = static_cast<int>(GetSetting(context, CONTEXT_SIZE_SETTING).GetValue<int64_t>());
	result->null_on_error = GetSetting(context, ON_ERROR_SETTING).ToString() == "null";
	result->cache_prefix = std::to_string(result->config.n_ctx) + '\n';
	for (auto &field : field_names) {
		// Field names can't contain control characters, so '\n' is an unambiguous separator.
		result->cache_prefix += field + '\n';
	}
	result->cache_prefix += '\n';
	result->config.n_threads = threads;
	result->config.n_threads_batch = threads;
	result->instructions = BuildInstructions(field_names);
	return std::move(result);
}

//===--------------------------------------------------------------------===//
// Execute
//===--------------------------------------------------------------------===//
static void CheckInterrupt(ClientContext &context) {
	if (context.IsInterrupted()) {
		throw InterruptException();
	}
}

// Runs one agent turn. Returns one entry per field, "" where there is no usable value.
// Throws IOException if inference itself fails.
static vector<string> Generate(ClientContext &context, agent_cpp::Agent &agent, const string &content,
                               const vector<string> &field_names) {
	vector<string> values(field_names.size());

	std::vector<common_chat_msg> messages(1);
	messages[0].role = "user";
	messages[0].content = content;

	string response;
	try {
		// The callback runs for every token, so a long generation can be cancelled.
		response = agent.run_loop(messages, [&context](const std::string &) { CheckInterrupt(context); });
	} catch (const InterruptException &) {
		throw;
	} catch (const std::exception &e) {
		throw IOException("ai_enrich: inference failed: %s", e.what());
	}

	auto doc = ReadJson(response);
	auto root = yyjson_doc_get_root(doc.get());
	if (!yyjson_is_obj(root) || yyjson_obj_size(root) != field_names.size()) {
		return values;
	}
	for (idx_t i = 0; i < field_names.size(); i++) {
		auto value = yyjson_obj_getn(root, field_names[i].data(), field_names[i].size());
		if (!yyjson_is_str(value)) {
			return vector<string>(field_names.size());
		}
		values[i] = ai_enrich::CleanValue(string(yyjson_get_str(value), yyjson_get_len(value)),
		                                  ai_enrich::AllowsUrl(field_names[i]));
	}
	return values;
}

static bool HasMissing(const vector<string> &values) {
	return std::any_of(values.begin(), values.end(), [](const string &v) { return v.empty(); });
}

// Runs one attempt. A failure either stops the query or, with ai_enrich_on_error = 'null',
// is logged and reported by returning false. Model loading errors always stop the query.
static bool TryGenerate(ClientContext &context, AIEnrichLocalState &local, unique_ptr<agent_cpp::Agent> &agent,
                        float temperature, const string &content, const vector<string> &field_names,
                        vector<string> &values) {
	if (!agent) {
		auto config = local.config;
		config.temp = temperature;
		agent = make_uniq<agent_cpp::Agent>(CreateAgent(config, local.instructions));
		CheckInterrupt(context);
	}
	try {
		values = Generate(context, *agent, content, field_names);
		return true;
	} catch (const IOException &e) {
		// The context may be half-updated after a failure, so start a fresh one next time.
		agent.reset();
		if (!local.null_on_error) {
			throw;
		}
		DUCKDB_LOG_WARNING(context, "%s", ErrorData(e).RawMessage());
		return false;
	}
}

// Rows with a rejected value get one sampled retry; values still rejected become NULL.
// Returns false if no attempt succeeded.
static bool Enrich(ClientContext &context, AIEnrichLocalState &local, const string &content,
                   const vector<string> &field_names, vector<string> &values) {
	if (!TryGenerate(context, local, local.agent, 0.0F, content, field_names, values)) {
		return false;
	}
	if (!HasMissing(values)) {
		return true;
	}
	vector<string> retry;
	if (TryGenerate(context, local, local.retry_agent, RETRY_TEMPERATURE, content, field_names, retry)) {
		for (idx_t i = 0; i < values.size(); i++) {
			if (values[i].empty()) {
				values[i] = std::move(retry[i]);
			}
		}
	}
	return true;
}

static void AIEnrichFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &field_names = state.expr.Cast<BoundFunctionExpression>().bind_info->Cast<AIEnrichBindData>().field_names;
	auto &local = ExecuteFunctionState::GetFunctionState(state)->Cast<AIEnrichLocalState>();
	auto &context = state.GetContext();
	auto cache = context.registered_state->GetOrCreate<AIEnrichCache>("ai_enrich_cache");
	auto &children = StructVector::GetEntries(result);

	for (idx_t row = 0; row < args.size(); row++) {
		CheckInterrupt(context);
		auto content = args.GetValue(0, row);
		if (content.IsNull()) {
			FlatVector::SetNull(result, row, true);
			continue;
		}
		auto text = content.ToString();
		auto key = local.cache_prefix + text;
		vector<string> values;
		if (!cache->Find(key, values)) {
			if (!Enrich(context, local, text, field_names, values)) {
				// Failed rows are NULL, and are not cached.
				FlatVector::SetNull(result, row, true);
				continue;
			}
			cache->Store(key, values);
		}
		for (idx_t i = 0; i < values.size(); i++) {
			children[i]->SetValue(row, values[i].empty() ? Value(LogicalType::VARCHAR) : Value(values[i]));
		}
	}
}

static void CheckContextSize(ClientContext &, SetScope, Value &value) {
	if (value.IsNull() || value.GetValue<int64_t>() < MIN_CONTEXT_SIZE ||
	    value.GetValue<int64_t>() > MAX_CONTEXT_SIZE) {
		throw InvalidInputException("%s must be between %d and %d", CONTEXT_SIZE_SETTING, MIN_CONTEXT_SIZE,
		                            MAX_CONTEXT_SIZE);
	}
}

static void CheckOnError(ClientContext &, SetScope, Value &value) {
	auto mode = value.IsNull() ? string() : StringUtil::Lower(value.ToString());
	if (mode != "null" && mode != "error") {
		throw InvalidInputException("%s must be 'null' or 'error'", ON_ERROR_SETTING);
	}
	value = Value(mode);
}

//===--------------------------------------------------------------------===//
// Registration
//===--------------------------------------------------------------------===//
static void LoadInternal(ExtensionLoader &loader) {
	ScalarFunction ai_enrich("ai_enrich", {LogicalType::VARCHAR, LogicalType::VARCHAR}, LogicalTypeId::STRUCT,
	                         AIEnrichFun, AIEnrichBind, /*bind_extended=*/nullptr, /*statistics=*/nullptr,
	                         AIEnrichInitLocalState);
	ai_enrich.null_handling = FunctionNullHandling::SPECIAL_HANDLING;
	// Sampled retries make results non-deterministic, and inference must not run during planning.
	ai_enrich.SetVolatile();
	loader.RegisterFunction(ai_enrich);

	auto &config = DBConfig::GetConfig(loader.GetDatabaseInstance());
	config.AddExtensionOption(CONTEXT_SIZE_SETTING, "ai_enrich: context window in tokens, per worker",
	                          LogicalType::BIGINT, Value::BIGINT(DEFAULT_CONTEXT_SIZE), CheckContextSize);
	config.AddExtensionOption(ON_ERROR_SETTING, "ai_enrich: 'null' or 'error' when inference fails on a row",
	                          LogicalType::VARCHAR, Value("error"), CheckOnError);
}

void AiEnrichExtension::Load(ExtensionLoader &loader) {
	LoadInternal(loader);
}

std::string AiEnrichExtension::Name() {
	return "ai_enrich";
}

std::string AiEnrichExtension::Version() const {
#ifdef EXT_VERSION_AI_ENRICH
	return EXT_VERSION_AI_ENRICH;
#else
	return "";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(ai_enrich, loader) {
	duckdb::LoadInternal(loader);
}
}
