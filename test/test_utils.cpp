#include "ai_enrich_utils.hpp"
#include <cassert>
#include <iostream>

using namespace ai_enrich;

int main() {
	assert(CleanValue("  Portland \n") == "Portland");
	assert(CleanValue("+44 20 7946 0000") == "+44 20 7946 0000");
	assert(CleanValue("Java (programming) [JVM]") == "Java (programming) [JVM]");
	assert(CleanValue("   ").empty());
	assert(CleanValue("{junk}").empty());
	assert(CleanValue("https://example.com").empty());
	std::string accented;
	for (int i = 0; i < 120; i++) {
		accented += "\xC3\xA9";
	}
	assert(CleanValue(accented) == accented);
	assert(CleanValue(accented + "e").empty());
	assert(HasDuplicateNames({"a", "A"}));
	assert(!HasDuplicateNames({"a", "b"}));
	assert(BuildGrammar({"a"}).find(R"("\"a\":" ws string)") != std::string::npos);
	std::cout << "ok\n";
}
