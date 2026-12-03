#pragma once
// examples/must.hpp - one helper every example uses: an example must not
// swallow a failure, so it reports it and stops.

#include <cstdio>
#include <cstdlib>

inline void must(const auto& result, const char* what) {
    if (!result) {
        std::fprintf(stderr, "%s failed: %s\n", what, result.error().message.c_str());
        std::exit(1);
    }
}
