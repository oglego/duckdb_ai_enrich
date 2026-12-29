#include "duckfill_mcp.hpp"

#include "duckfill_utils.hpp"
#include "mcp/mcp_client.h"

#include <chrono>
#include <stdexcept>
#include <thread>

namespace duckfill {

static constexpr int MAX_RETRIES = 3;
static constexpr int TIMEOUT_SECONDS = 60;

struct McpSearcher::Impl {
	McpSource source;
	agent_cpp::json base_arguments;
	std::shared_ptr<agent_cpp::MCPClient> client;
};

McpSearcher::McpSearcher(McpSource source) : impl(std::make_unique<Impl>()) {
	impl->base_arguments = agent_cpp::json::parse(source.arguments);
	impl->source = std::move(source);
}

McpSearcher::~McpSearcher() = default;

// HTTP errors carry the whole response body, so keep only their status. Other
// messages (unknown tool, connection refused) are worth showing once redacted.
static std::string SafeReason(const std::string &message, const std::string &url) {
	const std::string prefix = "HTTP error: ";
	auto at = message.find(prefix);
	if (at != std::string::npos) {
		return message.substr(at, prefix.size() + 3);
	}
	return Redact(message, url);
}

std::string McpSearcher::Search(const std::string &query) {
	for (int attempt = 0;; attempt++) {
		try {
			if (!impl->client) {
				agent_cpp::MCPClientConfig config;
				config.read_timeout_sec = TIMEOUT_SECONDS;
				auto client = agent_cpp::MCPClient::create(impl->source.url, config);
				client->initialize("duckdb_duckfill");
				impl->client = client;
			}
			auto arguments = impl->base_arguments;
			arguments[impl->source.query_argument] = query;
			auto result = impl->client->call_tool(impl->source.tool, arguments);
			std::string text;
			for (const auto &item : result.content) {
				if (item.type == "text" && !item.text.empty()) {
					text += item.text;
					text += '\n';
				}
			}
			if (result.is_error) {
				throw std::runtime_error("tool reported an error: " + text);
			}
			return text;
		} catch (const std::exception &e) {
			// The session may be stale, so reconnect next time.
			impl->client.reset();
			const auto reason = SafeReason(e.what(), impl->source.url);
			if (attempt >= MAX_RETRIES || !IsTransientError(reason)) {
				throw std::runtime_error(reason);
			}
			std::this_thread::sleep_for(std::chrono::seconds(1 << attempt));
		}
	}
}

} // namespace duckfill
