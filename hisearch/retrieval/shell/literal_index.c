// Read-only search on newline-terminated ASCII JSONL. Each stripe represents
// 64 line-aligned blocks. A 4-gram's hash selects a row; bit j says the gram
// MAY occur in block j. Collisions can only add work. Always verify the full
// literal(s) in the original line before returning its byte range.
#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>
#include <time.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

enum { BLOCK = 8192, ROWS = 4096, GRAM = 4 };

static size_t blocks(size_t n) { return (n + BLOCK - 1) / BLOCK; }

size_t index_bytes(size_t n) {
    size_t count = blocks(n);
    return ((count + 63) / 64 * ROWS + count + 1) * sizeof(uint64_t);
}

// Keep only the low 4 bytes, and ignore the ASCII case bit for filtering.
// The multiplication mixes the high-order gram bytes into the hash too.
static inline unsigned row(uint64_t window) {
    uint32_t gram = (uint32_t)window | 0x20202020u;
    return (gram * 0x7f4a7c15u) >> 20;
}

// Layout in the caller's zero-filled allocation: block offsets, then stripes.
int build_index(const unsigned char *src, size_t n, uint64_t *index) {
    if (!n || src[n - 1] != '\n') return 0;
    size_t count = blocks(n);
    uint64_t *table = index + count + 1;
    for (size_t b = 0; b < count; b++) {
        size_t end = (b + 1) * BLOCK;
        if (end >= n) {
            end = n;
        } else if (src[end - 1] != '\n') {
            size_t remaining = n - end;
            const unsigned char *lf = memchr(src + end, '\n', remaining < BLOCK ? remaining : BLOCK);
            if (!lf) return 0;
            end = (size_t)(lf - src) + 1;
        }
        index[b + 1] = end;
        uint64_t *stripe = table + (b / 64) * ROWS;
        uint64_t bit = UINT64_C(1) << (b % 64);
        uint64_t window = 0;
        for (size_t i = index[b]; i < end; i++) {
            unsigned char c = src[i];
            if (!c || c >= 128 || c == '\r') return 0;
            window = (window << 8) | c;
            stripe[row(window)] |= bit;
        }
    }
    return 1;
}

typedef struct {
    const unsigned char *text;
    size_t length;
    int insensitive;
    int word;
} Literal;

static inline unsigned char lower(unsigned char c) {
    return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
}

static inline int word_byte(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static inline int matches(const unsigned char *s, const Literal *term) {
    if (!term->insensitive) return memcmp(s, term->text, term->length) == 0;
    for (size_t i = 0; i < term->length; i++)
        if (lower(s[i]) != term->text[i]) return 0;
    return 1;
}

static const unsigned char *find_term(const unsigned char *p, const unsigned char *end,
                                      const Literal *term) {
    const unsigned char *start = p;
    size_t len = term->length;
    if ((size_t)(end - p) < len) return NULL;
    const unsigned char *last = end - len;
#ifdef __SSE2__
    // Test the first and last byte of 16 candidate starts together. The
    // scalar verification handles punctuation and mixed case exactly.
    __m128i mask = _mm_set1_epi8(term->insensitive ? 32 : 0);
    __m128i first_byte = _mm_or_si128(mask, _mm_set1_epi8(term->text[0]));
    __m128i last_byte = _mm_or_si128(mask, _mm_set1_epi8(term->text[len - 1]));
    while (last - p >= 15) {
        __m128i left = _mm_loadu_si128((const __m128i *)p);
        __m128i right = _mm_loadu_si128((const __m128i *)(p + len - 1));
        __m128i a = _mm_cmpeq_epi8(_mm_or_si128(left, mask), first_byte);
        __m128i b = _mm_cmpeq_epi8(_mm_or_si128(right, mask), last_byte);
        unsigned bits = _mm_movemask_epi8(_mm_and_si128(a, b));
        while (bits) {
            const unsigned char *candidate = p + __builtin_ctz(bits);
            if ((!term->word || ((candidate == start || !word_byte(candidate[-1])) &&
                                  (candidate + len == end || !word_byte(candidate[len])))) &&
                matches(candidate, term)) return candidate;
            bits &= bits - 1;
        }
        p += 16;
    }
#endif
    for (; p <= last; p++)
        if ((!term->word || ((p == start || !word_byte(p[-1])) &&
                              (p + len == end || !word_byte(p[len])))) &&
            matches(p, term)) return p;
    return NULL;
}

int search_index(const unsigned char *src, size_t n, const uint64_t *index,
                    const Literal *terms, size_t num_terms, size_t limit, uint64_t *ranges, double deadline) {
    size_t found = 0, count = blocks(n);
    const uint64_t *table = index + count + 1;
    for (size_t base = 0; base < count; base += 64) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec + now.tv_nsec * 1e-9 >= deadline) return -1;
        const uint64_t *stripe = table + (base / 64) * ROWS;
        uint64_t candidates = UINT64_MAX;
        for (size_t k = 0; k < num_terms && candidates; k++) {
            uint64_t window = 0;
            for (size_t i = 0; i < terms[k].length && candidates; i++) {
                window = (window << 8) | terms[k].text[i];
                if (i + 1 >= GRAM) candidates &= stripe[row(window)];
            }
        }
        while (candidates) {
            size_t b = base + __builtin_ctzll(candidates);
            if (b >= count) break;
            candidates &= candidates - 1;
            const unsigned char *p = src + index[b], *end = src + index[b + 1];
            while (p < end) {
                const unsigned char *hit = find_term(p, end, terms);
                if (!hit) break;
                const unsigned char *prev = memrchr(p, '\n', hit - p);
                const unsigned char *line = prev ? prev + 1 : p;
                const unsigned char *lf = memchr(hit, '\n', end - hit);
                if (!lf) break;
                p = lf + 1;
                size_t k = 1;
                while (k < num_terms && find_term(line, lf, terms + k)) k++;
                if (k == num_terms) {
                    // A count-only query needs no per-line storage.
                    if (ranges) {
                        ranges[2 * found] = line - src;
                        ranges[2 * found + 1] = p - src;
                    }
                    if (++found == limit) return found;
                }
            }
        }
    }
    return found;
}
