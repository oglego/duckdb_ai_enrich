#pragma once

// Pure helpers with no DuckDB or llama.cpp dependency, so they can be unit tested.

#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace duckfill {

// Longest accepted value in code points. The grammar allows one more, so that a value
// which was cut off can be told apart and rejected.
static constexpr size_t MAX_FIELD_VALUE_LENGTH = 120;

inline size_t Utf8Length(std::string_view value) {
	size_t length = 0;
	for (unsigned char c : value) {
		length += (c & 0xC0) != 0x80;
	}
	return length;
}

inline std::string ToLower(std::string value) {
	for (auto &c : value) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	return value;
}

// Whether a field's name says its value should be a URL. Matches whole words only,
// split at punctuation, spaces and lower-to-upper case changes.
inline bool AllowsUrl(std::string_view field_name) {
	static const std::unordered_set<std::string> url_words = {"url",     "urls",     "link",     "links",
	                                                          "website", "websites", "homepage", "websiteurl"};
	std::string word;
	bool prev_lower = false;
	auto flush = [&]() {
		bool match = !word.empty() && url_words.count(word) != 0;
		word.clear();
		return match;
	};
	for (unsigned char c : field_name) {
		if (!std::isalnum(c) || (prev_lower && std::isupper(c))) {
			if (flush()) {
				return true;
			}
		}
		if (std::isalnum(c)) {
			word += static_cast<char>(std::tolower(c));
		}
		prev_lower = std::islower(c) != 0;
	}
	return flush();
}

// Trims whitespace, then returns "" for the common failure modes of small models.
inline std::string CleanValue(std::string_view value, bool allow_url = false) {
	// Checked before trimming, which could otherwise hide that the value was cut off.
	if (Utf8Length(value) > MAX_FIELD_VALUE_LENGTH) {
		return {};
	}
	constexpr std::string_view whitespace = " \t\n\r\f\v";
	const auto start = value.find_first_not_of(whitespace);
	if (start == std::string_view::npos) {
		return {};
	}
	const auto trimmed = value.substr(start, value.find_last_not_of(whitespace) - start + 1);
	if (std::string_view("<{[/").find(trimmed[0]) != std::string_view::npos ||
	    (!allow_url && (trimmed.rfind("http://", 0) == 0 || trimmed.rfind("https://", 0) == 0))) {
		return {};
	}
	return std::string(trimmed);
}

// DuckDB STRUCT field names are case-insensitive.
inline bool HasDuplicateNames(const std::vector<std::string> &names) {
	std::unordered_set<std::string> seen;
	for (const auto &name : names) {
		if (!seen.insert(ToLower(name)).second) {
			return true;
		}
	}
	return false;
}

// The first max_chars code points, so a UTF-8 sequence is never split.
inline std::string Truncate(std::string_view value, size_t max_chars) {
	size_t chars = 0;
	for (size_t i = 0; i < value.size(); i++) {
		if ((static_cast<unsigned char>(value[i]) & 0xC0) != 0x80 && chars++ == max_chars) {
			return std::string(value.substr(0, i));
		}
	}
	return std::string(value);
}

// Row content followed by the field names, as Databricks builds its search query.
inline std::string BuildSearchQuery(std::string_view content, const std::vector<std::string> &field_names,
                                    size_t max_chars) {
	std::string query(content);
	for (const auto &field : field_names) {
		query.push_back(' ');
		query.append(field);
	}
	return Truncate(query, max_chars);
}

// Makes a server's error message safe to show: hides long parts of the URL (where API keys
// go) if the server echoed them, drops control characters and limits the length.
inline std::string Redact(std::string message, const std::string &url) {
	const auto scheme = url.find("://");
	size_t start = scheme == std::string::npos ? 0 : scheme + 3;
	while (start < url.size()) {
		size_t end = url.find_first_of("/?&=#@:", start);
		end = end == std::string::npos ? url.size() : end;
		if (end - start >= 8) {
			const auto secret = url.substr(start, end - start);
			for (size_t at = message.find(secret); at != std::string::npos; at = message.find(secret, at + 3)) {
				message.replace(at, secret.size(), "***");
			}
		}
		start = end + 1;
	}
	for (auto &c : message) {
		if (static_cast<unsigned char>(c) < 0x20) {
			c = ' ';
		}
	}
	return Truncate(message, 200);
}

inline bool IsTransientError(const std::string &reason) {
	for (auto marker : {"HTTP error: 429", "HTTP error: 500", "HTTP error: 502", "HTTP error: 503", "HTTP error: 504",
	                    "RESOURCE_EXHAUSTED", "RATE_LIMIT_EXCEEDED"}) {
		if (reason.find(marker) != std::string::npos) {
			return true;
		}
	}
	return false;
}

// A flat JSON object with the fields in schema order.
inline std::string BuildGrammar(const std::vector<std::string> &field_names) {
	std::string grammar = R"(root ::= "{" ws)";
	for (size_t i = 0; i < field_names.size(); i++) {
		std::string name;
		for (char c : field_names[i]) {
			// Escape once for JSON, then again for the GBNF literal.
			if (c == '"') {
				name += R"(\\\")";
			} else if (c == '\\') {
				name += R"(\\\\)";
			} else {
				name += c;
			}
		}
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
  ){0,)" + std::to_string(MAX_FIELD_VALUE_LENGTH + 1) +
	           R"(} "\"" ws

ws ::= | " " | "\n" [ \t]{0,20}
)";
	return grammar;
}

} // namespace duckfill
