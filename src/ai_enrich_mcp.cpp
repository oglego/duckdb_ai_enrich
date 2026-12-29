#include "ai_enrich_mcp.hpp"

#include "mcp/mcp_client.h"

#include <chrono>
#include <stdexcept>
#include <thread>

namespace ai_enrich {

static constexpr int MAX_RETRIES = 3;
static constexpr int TIMEOUT_SECONDS = 60;

struct McpSearcher::Impl {
	McpSource source;
	std::shared_ptr<agent_cpp::MCPClient> client;
};

McpSearcher::McpSearcher(McpSource source) : impl(new Impl()) {
	impl->source = std::move(source);
}

McpSearcher::~McpSearcher() = default;

// The client's messages can carry the response body, so keep only the status.
static std::string SafeReason(const std::string &message) {
	const std::string prefix = "HTTP error: ";
	auto at = message.find(prefix);
	if (at != std::string::npos) {
		return message.substr(at, prefix.size() + 3);
	}
	return "request failed";
}

static bool IsTransient(const std::string &reason) {
	for (auto status : {"429", "500", "502", "503", "504"}) {
		if (reason == std::string("HTTP error: ") + status) {
			return true;
		}
	}
	return false;
}

std::string McpSearcher::Search(const std::string &query) {
	for (int attempt = 0;; attempt++) {
		try {
			if (!impl->client) {
				agent_cpp::MCPClientConfig config;
				config.read_timeout_sec = TIMEOUT_SECONDS;
				auto client = agent_cpp::MCPClient::create(impl->source.url, config);
				client->initialize("duckdb_ai_enrich");
				impl->client = client;
			}
			auto arguments = agent_cpp::json::parse(impl->source.arguments);
			arguments[impl->source.query_argument] = query;
			auto result = impl->client->call_tool(impl->source.tool, arguments);
			if (result.is_error) {
				throw std::runtime_error("tool reported an error");
			}
			std::string text;
			for (auto &item : result.content) {
				if (item.type == "text" && !item.text.empty()) {
					text += item.text + "\n";
				}
			}
			return text;
		} catch (const std::exception &e) {
			// The session may be stale, so reconnect next time.
			impl->client.reset();
			const std::string message = e.what();
			const auto reason = message == "tool reported an error" ? message : SafeReason(message);
			if (attempt >= MAX_RETRIES || !IsTransient(reason)) {
				throw std::runtime_error(reason);
			}
			std::this_thread::sleep_for(std::chrono::seconds(1 << attempt));
		}
	}
}

} // namespace ai_enrich
