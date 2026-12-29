#include "duckfill_utils.hpp"
#include <cstdlib>
#include <iostream>

using namespace duckfill;

// Unlike assert, stays active in release builds.
#define CHECK(condition)                                                                                               \
	do {                                                                                                               \
		if (!(condition)) {                                                                                            \
			std::cerr << "line " << __LINE__ << ": " << #condition << "\n";                                            \
			std::exit(1);                                                                                              \
		}                                                                                                              \
	} while (0)

int main() {
	CHECK(CleanValue("  Portland \n") == "Portland");
	CHECK(CleanValue("+44 20 7946 0000") == "+44 20 7946 0000");
	CHECK(CleanValue("Java (programming) [JVM]") == "Java (programming) [JVM]");
	CHECK(CleanValue("   ").empty());
	CHECK(CleanValue("{junk}").empty());
	CHECK(CleanValue("https://example.com").empty());
	std::string accented;
	for (int i = 0; i < 120; i++) {
		accented += "\xC3\xA9";
	}
	CHECK(CleanValue(accented) == accented);
	CHECK(CleanValue(accented + "e").empty());
	CHECK(HasDuplicateNames({"a", "A"}));
	CHECK(!HasDuplicateNames({"a", "b"}));
	CHECK(BuildGrammar({"a"}).find(R"("\"a\":" ws string)") != std::string::npos);
	CHECK(CleanValue("https://example.com", true) == "https://example.com");
	CHECK(AllowsUrl("Company_Website"));
	CHECK(AllowsUrl("logo_url"));
	CHECK(!AllowsUrl("industry"));
	CHECK(AllowsUrl("companyURL"));
	CHECK(AllowsUrl("Home Page Link"));
	CHECK(!AllowsUrl("linkedin_followers"));
	CHECK(!AllowsUrl("burlington_office"));
	// A value that reached the grammar's limit was cut off, even if trimming would shorten it.
	CHECK(CleanValue(std::string(120, 'a') + " ").empty());
	CHECK(BuildGrammar({"a"}).find("{0,121}") != std::string::npos);
	CHECK(Truncate("abc", 5) == "abc");
	CHECK(Truncate("a\xC3\xA9z", 2) == "a\xC3\xA9");
	CHECK(BuildSearchQuery("Acme", {"industry", "city"}, 400) == "Acme industry city");
	CHECK(BuildSearchQuery("Acme", {"industry"}, 6) == "Acme i");
	CHECK(Redact("bad key abcdefgh123", "https://x.io/mcp?key=abcdefgh123") == "bad key ***");
	CHECK(Redact("no\ntool", "https://x.io/mcp") == "no tool");
	CHECK(IsTransientError("tool reported an error: RESOURCE_EXHAUSTED"));
	CHECK(!IsTransientError("JSON-RPC error -32602: unknown tool"));
	std::cout << "ok\n";
}
