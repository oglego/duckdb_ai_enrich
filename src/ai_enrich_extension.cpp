#define DUCKDB_EXTENSION_MAIN

#include "ai_enrich_extension.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/scalar_function.hpp"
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

namespace duckdb {

using namespace duckdb_yyjson;

// Cap on one generated value, enforced by both the grammar and the sanity check.
static constexpr idx_t MAX_FIELD_VALUE_LENGTH = 120;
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
// Prompt and grammar
//===--------------------------------------------------------------------===//
// A flat JSON object with the fields in schema order.
static string BuildGrammar(const vector<string> &field_names) {
	string grammar = R"(root ::= "{" ws)";
	for (idx_t i = 0; i < field_names.size(); i++) {
		auto name = StringUtil::Replace(StringUtil::Replace(field_names[i], "\\", "\\\\"), "\"", "\\\"");
		if (i > 0) {
			grammar += R"( "," ws)";
		}
		grammar += R"( "\")" + name + R"(\":" ws string)";
	}
	grammar += R"( "}" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4})
  ){0,)" + std::to_string(MAX_FIELD_VALUE_LENGTH) +
	           R"(} "\"" ws

ws ::= | " " | "\n" [ \t]{0,20}
)";
	return grammar;
}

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

struct AIEnrichLocalState : public FunctionLocalState {
	AIEnrichLocalState(agent_cpp::Agent agent_p, agent_cpp::Agent retry_agent_p)
	    : agent(std::move(agent_p)), retry_agent(std::move(retry_agent_p)) {
	}

	agent_cpp::Agent agent;
	agent_cpp::Agent retry_agent;
};

static unique_ptr<FunctionLocalState> AIEnrichInitLocalState(ExpressionState &state, const BoundFunctionExpression &,
                                                             FunctionData *bind_data) {
	auto &field_names = bind_data->Cast<AIEnrichBindData>().field_names;

	// Divide cores across DuckDB workers to avoid oversubscribing the host.
	auto workers = MaxValue<int32_t>(1, TaskScheduler::GetScheduler(state.GetContext()).NumberOfThreads());
	auto threads = MaxValue<int>(1, static_cast<int>(std::thread::hardware_concurrency()) / workers);

	agent_cpp::ModelConfig config;
	config.grammar = BuildGrammar(field_names);
	config.temp = 0.0F;
	config.n_threads = threads;
	config.n_threads_batch = threads;
	auto retry_config = config;
	retry_config.temp = RETRY_TEMPERATURE;

	auto instructions = BuildInstructions(field_names);
	auto agent = CreateAgent(config, instructions);
	auto retry_agent = CreateAgent(retry_config, instructions);
	return make_uniq<AIEnrichLocalState>(std::move(agent), std::move(retry_agent));
}

//===--------------------------------------------------------------------===//
// Execute
//===--------------------------------------------------------------------===//
// Trims leading whitespace and '+', then returns "" for the common failure
// modes of small models, even when they are grammar-valid.
static string CleanValue(string value) {
	idx_t start = 0;
	while (start < value.size() && (value[start] == '+' || StringUtil::CharacterIsSpace(value[start]))) {
		start++;
	}
	value.erase(0, start);

	bool garbled = value.size() > MAX_FIELD_VALUE_LENGTH || value.find_first_of("<>{}[]") != string::npos ||
	               StringUtil::StartsWith(value, "/") || StringUtil::StartsWith(value, "http://") ||
	               StringUtil::StartsWith(value, "https://");
	return garbled ? string() : value;
}

// Runs one agent turn. Returns one entry per field, "" where there is no usable value.
static vector<string> Generate(agent_cpp::Agent &agent, const string &content, const vector<string> &field_names) {
	vector<string> values(field_names.size());

	std::vector<common_chat_msg> messages(1);
	messages[0].role = "user";
	messages[0].content = content;

	string response;
	try {
		response = agent.run_loop(messages);
	} catch (const agent_cpp::Error &) {
		return values;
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
		values[i] = CleanValue(string(yyjson_get_str(value), yyjson_get_len(value)));
	}
	return values;
}

// Rows with a rejected value get one sampled retry; values still rejected become NULL.
static void AIEnrichFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &field_names = state.expr.Cast<BoundFunctionExpression>().bind_info->Cast<AIEnrichBindData>().field_names;
	auto &local = ExecuteFunctionState::GetFunctionState(state)->Cast<AIEnrichLocalState>();
	auto &children = StructVector::GetEntries(result);

	for (idx_t row = 0; row < args.size(); row++) {
		auto content = args.GetValue(0, row);
		vector<string> values(field_names.size());
		if (!content.IsNull()) {
			auto text = content.ToString();
			values = Generate(local.agent, text, field_names);
			if (std::any_of(values.begin(), values.end(), [](const string &v) { return v.empty(); })) {
				auto retry = Generate(local.retry_agent, text, field_names);
				for (idx_t i = 0; i < values.size(); i++) {
					if (values[i].empty()) {
						values[i] = std::move(retry[i]);
					}
				}
			}
		}
		for (idx_t i = 0; i < values.size(); i++) {
			children[i]->SetValue(row, values[i].empty() ? Value(LogicalType::VARCHAR) : Value(values[i]));
		}
	}
}

//===--------------------------------------------------------------------===//
// Registration
//===--------------------------------------------------------------------===//
static void LoadInternal(ExtensionLoader &loader) {
	ScalarFunction ai_enrich("ai_enrich", {LogicalType::VARCHAR, LogicalType::VARCHAR}, LogicalTypeId::STRUCT,
	                         AIEnrichFun, AIEnrichBind, /*bind_extended=*/nullptr, /*statistics=*/nullptr,
	                         AIEnrichInitLocalState);
	ai_enrich.null_handling = FunctionNullHandling::SPECIAL_HANDLING;
	loader.RegisterFunction(ai_enrich);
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
