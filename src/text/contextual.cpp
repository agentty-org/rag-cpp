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

// A leading front-matter block, YAML ("---" fences) or TOML ("+++"): its
// body, its fence, and the document after it. Absent: empty body and fence,
// the whole document (minus a UTF-8 BOM) as the rest.
struct FrontMatter {
    std::string_view body;
    std::string_view fence;
    std::string_view rest;
};
FrontMatter split_front_matter(std::string_view s) {
    if (s.starts_with("\xEF\xBB\xBF")) s.remove_prefix(3);
    auto line_end = [&](std::size_t at) {
        auto nl = s.find('\n', at);
        return nl == std::string_view::npos ? s.size() : nl;
    };
    auto bare = [](std::string_view l) {
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.remove_suffix(1);
        return l;
    };
    const auto open = bare(s.substr(0, line_end(0)));
    if (open != "---" && open != "+++") return {{}, {}, s};
    std::size_t at = line_end(0) + 1;
    while (at < s.size()) {
        const std::size_t e = line_end(at);
        if (bare(s.substr(at, e - at)) == open)
            return {s.substr(line_end(0) + 1, at - line_end(0) - 1), open,
                    e < s.size() ? s.substr(e + 1) : std::string_view{}};
        at = e + 1;
    }
    return {{}, {}, s};   // unclosed: not front matter
}

std::string_view trim(std::string_view v) {
    while (!v.empty() && std::isspace((unsigned char)v.front())) v.remove_prefix(1);
    while (!v.empty() && std::isspace((unsigned char)v.back()))  v.remove_suffix(1);
    return v;
}

// The title value of a front-matter block, unquoted: YAML `title: x` (a
// folded or literal block `title: >` takes its first indented line) or TOML
// `title = "x"`. Empty when absent.
std::string_view fm_title(const FrontMatter& fm) {
    std::string_view body = fm.body;
    const char sep = fm.fence == "+++" ? '=' : ':';
    bool block = false;
    while (!body.empty()) {
        auto nl = body.find('\n');
        auto line = body.substr(0, nl);
        body = nl == std::string_view::npos ? std::string_view{} : body.substr(nl + 1);
        if (block) {
            if (line.empty() || !std::isspace((unsigned char)line.front())) return {};
            return trim(line);
        }
        if (!line.starts_with("title")) continue;
        auto after = trim(line.substr(5));
        if (after.empty() || after.front() != sep) continue;
        auto v = trim(after.substr(1));
        if (sep == ':' && !v.empty() && (v.front() == '>' || v.front() == '|')) {
            block = true;
            continue;
        }
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front())
            v = v.substr(1, v.size() - 2);
        return v;
    }
    return {};
}

// A line as a title would read in it: trimmed, without ATX heading marks or a
// front-matter `title` key.
std::string_view title_form(std::string_view line) {
    line = trim(line);
    while (!line.empty() && (line.front() == '#' || line.front() == ' ')) line.remove_prefix(1);
    if (line.starts_with("title")) {
        auto after = trim(line.substr(5));
        if (!after.empty() && (after.front() == ':' || after.front() == '=')) {
            line = trim(after.substr(1));
            if (line.size() >= 2 && (line.front() == '"' || line.front() == '\'')
                && line.back() == line.front())
                line = line.substr(1, line.size() - 2);
        }
    }
    return line;
}

// Whether some line of `chunk` is the title itself, so prepending it repeats
// the chunk. A title merely mentioned mid-sentence is not held.
bool holds_title(std::string_view chunk, std::string_view title) {
    if (title.empty()) return true;
    while (!chunk.empty()) {
        auto nl = chunk.find('\n');
        if (title_form(chunk.substr(0, nl)) == title) return true;
        chunk = nl == std::string_view::npos ? std::string_view{} : chunk.substr(nl + 1);
    }
    return false;
}

// A setext underline ("=====" or "-----"): heading markup, not a sentence.
bool is_underline(std::string_view s) {
    s = trim(s);
    return !s.empty() && (s.find_first_not_of('=') == std::string_view::npos
                          || s.find_first_not_of('-') == std::string_view::npos);
}

// The document's title: front matter's title when it has one, else the
// first non-empty line after any front matter, without heading marks.
std::string_view doc_title(std::string_view document) {
    const auto fm = split_front_matter(document);
    if (auto t = fm_title(fm); !t.empty()) return t;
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
        // Nor the title again as its heading ("# Title"), nor a setext underline.
        if (title_form(p.sentences[i]) == p.title || is_underline(p.sentences[i])) continue;
        std::size_t ov = 0;
        for (const auto& t : p.sent_tokens[i]) if (cset.count(t)) ++ov;
        if (ov > best_overlap) { best_overlap = ov; best = p.sentences[i]; }
    }
    // Same rule for the title: a chunk with a line that IS the title (its
    // heading, its front-matter key, or the whole of a one-line document)
    // gains nothing from it but a repeat.
    std::string out = holds_title(chunk, p.title) ? std::string{} : p.title;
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
