#pragma once

// Kept free of agent.cpp and DuckDB types.

#include <memory>
#include <string>

namespace ai_enrich {

struct McpSource {
	std::string url;
	std::string tool;
	std::string query_argument = "query";
	// Extra tool arguments, as a JSON object.
	std::string arguments = "{}";
	size_t max_query_chars = 400;
};

// One connection to one MCP server. Not thread-safe: use one per worker.
class McpSearcher {
public:
	explicit McpSearcher(McpSource source);
	~McpSearcher();

	// The tool's text output, "" if it found nothing. Throws std::runtime_error on failure.
	// Messages never include the URL or the server's reply, which may hold an API key.
	std::string Search(const std::string &query);

private:
	struct Impl;
	std::unique_ptr<Impl> impl;
};

} // namespace ai_enrich
