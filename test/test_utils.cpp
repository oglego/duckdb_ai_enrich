#include "ai_enrich_utils.hpp"
#include <cstdlib>
#include <iostream>

using namespace ai_enrich;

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
	std::cout << "ok\n";
}
