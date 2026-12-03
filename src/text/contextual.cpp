// rag/text/contextual.cpp — Anthropic Contextual Retrieval situating context.

#include "rag/text/contextual.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <unordered_set>

#include "rag/text/tokenizer.hpp"

namespace rag::text {
namespace {

std::vector<std::string_view> doc_sentences(std::string_view s) {
    std::vector<std::string_view> out;
    std::size_t start = 0;
    for (std::size_t i = 0; i < s.size(); ++i)
        if (s[i] == '.' || s[i] == '!' || s[i] == '?' || s[i] == '\n') {
            auto p = s.substr(start, i - start + 1);
            while (!p.empty() && std::isspace((unsigned char)p.front())) p.remove_prefix(1);
            while (!p.empty() && std::isspace((unsigned char)p.back()))  p.remove_suffix(1);
            if (p.size() > 8) out.push_back(p);
            start = i + 1;
        }
    if (start < s.size()) {
        auto p = s.substr(start);
        while (!p.empty() && std::isspace((unsigned char)p.front())) p.remove_prefix(1);
        while (!p.empty() && std::isspace((unsigned char)p.back()))  p.remove_suffix(1);
        if (p.size() > 8) out.push_back(p);
    }
    return out;
}

// A leading YAML front-matter block ("---" ... "---"): its body and the
// document after it. Absent: empty body, the whole document as the rest.
struct FrontMatter {
    std::string_view yaml;
    std::string_view rest;
};
FrontMatter split_front_matter(std::string_view s) {
    auto line_end = [&](std::size_t at) {
        auto nl = s.find('\n', at);
        return nl == std::string_view::npos ? s.size() : nl;
    };
    auto is_fence = [](std::string_view l) {
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.remove_suffix(1);
        return l == "---";
    };
    if (!is_fence(s.substr(0, line_end(0)))) return {{}, s};
    std::size_t at = line_end(0) + 1;
    while (at < s.size()) {
        const std::size_t e = line_end(at);
        if (is_fence(s.substr(at, e - at)))
            return {s.substr(line_end(0) + 1, at - line_end(0) - 1),
                    e < s.size() ? s.substr(e + 1) : std::string_view{}};
        at = e + 1;
    }
    return {{}, s};   // unclosed: not front matter
}

std::string_view trim(std::string_view v) {
    while (!v.empty() && std::isspace((unsigned char)v.front())) v.remove_prefix(1);
    while (!v.empty() && std::isspace((unsigned char)v.back()))  v.remove_suffix(1);
    return v;
}

// The `title:` value of a front-matter block, unquoted; empty when absent.
std::string_view yaml_title(std::string_view yaml) {
    while (!yaml.empty()) {
        auto nl = yaml.find('\n');
        auto line = yaml.substr(0, nl);
        yaml = nl == std::string_view::npos ? std::string_view{} : yaml.substr(nl + 1);
        if (!line.starts_with("title:")) continue;
        auto v = trim(line.substr(6));
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front())
            v = v.substr(1, v.size() - 2);
        return v;
    }
    return {};
}

// The document's title: front matter's `title:` when it has one, else the
// first non-empty line after any front matter, without heading marks.
std::string_view doc_title(std::string_view document) {
    const auto fm = split_front_matter(document);
    if (auto t = yaml_title(fm.yaml); !t.empty()) return t;
    std::string_view s = fm.rest;
    while (!s.empty()) {
        auto nl = s.find('\n');
        auto line = trim(s.substr(0, nl));
        s = nl == std::string_view::npos ? std::string_view{} : s.substr(nl + 1);
        while (!line.empty() && (line.front() == '#' || line.front() == ' ')) line.remove_prefix(1);
        if (!line.empty()) return line;
    }
    return {};
}

} // namespace

namespace {

// A document prepared ONCE for contextualizing all of its chunks: its title,
// its sentences, and each sentence's token set.
//
// This exists because the obvious implementation — call extractive_context()
// per chunk — re-splits and re-tokenizes the ENTIRE document for every chunk of
// it, which is O(chunks x document) per document and made contextual ingest
// 5.3x the baseline on bench/contextual_bench.cpp. The document only has to be
// read once; only the chunk side varies.
struct PreparedDoc {
    std::string                                    title;
    std::vector<std::string_view>                  sentences;
    std::vector<std::vector<std::string>>          sent_tokens;   // parallel to sentences
};

PreparedDoc prepare(const Tokenizer& tok, std::string_view document) {
    PreparedDoc p;
    p.title     = std::string(doc_title(document));
    // Front matter is metadata (keys and values), not prose to quote.
    p.sentences = doc_sentences(split_front_matter(document).rest);
    p.sent_tokens.reserve(p.sentences.size());
    for (auto s : p.sentences) p.sent_tokens.push_back(tok.tokenize(s));
    return p;
}

// The chunk-varying half of extractive_context().
std::string situate(const Tokenizer& tok, const PreparedDoc& p, std::string_view chunk) {
    auto ctoks = tok.tokenize(chunk);
    std::unordered_set<std::string> cset(ctoks.begin(), ctoks.end());
    std::string_view best;
    std::size_t best_overlap = 0;
    for (std::size_t i = 0; i < p.sentences.size(); ++i) {
        // Skip a sentence the chunk already contains: repeating the chunk back
        // to itself situates nothing.
        if (chunk.find(p.sentences[i]) != std::string_view::npos) continue;
        // Nor the title again, as its heading line ("# Title").
        auto s = p.sentences[i];
        while (!s.empty() && (s.front() == '#' || s.front() == ' ')) s.remove_prefix(1);
        if (!p.title.empty() && s == p.title) continue;
        std::size_t ov = 0;
        for (const auto& t : p.sent_tokens[i]) if (cset.count(t)) ++ov;
        if (ov > best_overlap) { best_overlap = ov; best = p.sentences[i]; }
    }
    // Same rule for the title: a chunk that holds it (the first chunk, or a
    // one-line document) gains nothing from it but a repeat.
    std::string out = chunk.find(p.title) == std::string_view::npos ? p.title : std::string{};
    if (!best.empty()) { if (!out.empty()) out += " — "; out += std::string(best); }
    return out;
}

} // namespace

std::string extractive_context(std::string_view document, std::string_view chunk) {
    Tokenizer tok;
    return situate(tok, prepare(tok, document), chunk);
}

void contextualize(std::vector<Chunk>& chunks, std::string_view document,
                   const Contextualizer& ctx) {
    Tokenizer tok;
    // Prepared lazily: with an LLM contextualizer that never fails, the
    // extractive path is dead code and the document is never tokenized at all.
    std::optional<PreparedDoc> prepared;

    for (auto& ch : chunks) {
        std::string situating;
        if (ctx) {
            // A contextualizer that errors on one chunk falls back for THAT
            // chunk. A flaky model must not be able to reject a document.
            if (auto r = ctx(document, ch.text)) situating = std::move(*r);
        }
        if (situating.empty()) {
            if (!prepared) prepared = prepare(tok, document);
            situating = situate(tok, *prepared, ch.text);
        }
        if (situating.empty()) continue;
        // Preserve any existing heading breadcrumb; prepend the situating blurb.
        if (ch.context.empty()) ch.context = std::move(situating);
        else ch.context = situating + "\n" + ch.context;
    }
}

} // namespace rag::text
