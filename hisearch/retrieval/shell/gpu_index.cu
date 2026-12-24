// GPU mirror of LiteralIndex. All indices refer to immutable, LF-terminated
// ASCII input validated by build_index in literal_index.c. No generated code.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace hisearch {
using Byte = unsigned char;
using Mask = unsigned long long;
using U = unsigned;
constexpr int Batch = 8, MaxHits = 128, Rows = 4096;
constexpr U Full = 0xffffffffu;

struct Part {
    int start, length, stage, flags;
};
enum { IgnoreCase = 1, Word = 2, Begin = 4, End = 8, Continue = 16 };
struct Query {
    int limit, parts, grams;
    Part part[16];
    int gram[32];
    Byte text[1024]; // NUL represents a single-byte wildcard
};
struct Result {
    U count, ids[MaxHits];
};
struct Source {
    const Byte *data;
    size_t size;
    const Mask *index;
};
struct Range {
    const Byte *ptr;
    size_t size, number;
};
struct View {
    const Byte *text;
    const Mask *table;
    const size_t *offset;
    const U *first;
    U blocks, stripes, words, groups, pages;
};
struct Work {
    U *blocks, *bits;
    U candidates, hits, high;
};

__device__ bool word(Byte x) {
    return (x >= '0' && x <= '9') || ((x | 32) >= 'a' && (x | 32) <= 'z') || x == '_';
}

__device__ bool matches(const Query &q, Part p, const Byte *line, int i, int n) {
    if ((p.flags & Begin) && i != 0) return false;
    if ((p.flags & End) && i + p.length != n) return false;
    if (p.flags & Word) {
        if (i && word(line[i-1])) return false;
        if (i + p.length < n && word(line[i + p.length])) return false;
    }
    for (int j = 0; j < p.length; ++j) {
        Byte c = line[i+j], need = q.text[p.start+j];
        if ((p.flags & IgnoreCase) && c >= 'A' && c <= 'Z') c += 32;
        if (need && c != need) return false;
    }
    return true;
}

// All lanes agree on the earliest end. For a chain separated by .* the
// earliest possible end leaves the longest possible suffix for the next part.
__device__ bool verify(const Query &q, const Byte *line, int n) {
    int lane = threadIdx.x % 32;
    for (int k = 0; k < q.parts;) {
        int stage = q.part[k].stage;
        bool ok = false;
        while (k < q.parts && q.part[k].stage == stage) {
            int pos = 0;
            bool chain = !ok;
            Part p;
            do {
                p = q.part[k++];
                if (!chain) continue;
                chain = false;
                for (int base = pos; base <= n - p.length; base += 32) {
                    int i = base + lane;
                    U mask = __ballot_sync(Full, i <= n-p.length && matches(q, p, line, i, n));
                    if (mask) {
                        pos = base + __ffs(mask) - 1 + p.length;
                        chain = true;
                        break;
                    }
                }
            } while (p.flags & Continue);
            ok |= chain;
        }
        if (!ok) return false;
    }
    return true;
}

// A warp intersects the necessary 4-gram rows of a 64-block stripe.
// Hash collisions only add candidates. Alternatives never supply required grams.
__global__ void filter(View v, const Query *queries, Work *work) {
    const Query &q = queries[blockIdx.y];
    if (!q.grams) return;
    Work &w = work[blockIdx.y];
    U stripe = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (stripe >= v.stripes) return;
    int lane = threadIdx.x % 32;
    Mask mask = lane < q.grams ? v.table[size_t(stripe)*Rows + q.gram[lane]] : ~Mask(0);
    for (int d = 16; d; d >>= 1) mask &= __shfl_down_sync(Full, mask, d);
    mask = __shfl_sync(Full, mask, 0);
    if (!mask) return;
    U base = lane == 0 ? atomicAdd(&w.candidates, __popcll(mask)) : 0;
    base = __shfl_sync(Full, base, 0);
    for (int bit = lane; bit < 64; bit += 32) {
        Mask flag = Mask(1) << bit;
        if (mask & flag) w.blocks[base + __popcll(mask & (flag-1))] = stripe*64 + bit;
    }
}

__global__ void scan(View v, const Query *queries, Work *work) {
    Work &w = work[blockIdx.y];
    const Query &q = queries[blockIdx.y];
    U count = q.grams ? w.candidates : v.blocks;
    U lane = threadIdx.x % 32;
    for (U j = (blockIdx.x * blockDim.x + threadIdx.x)/32; j < count; j += gridDim.x*blockDim.x/32) {
        U block = q.grams ? w.blocks[j] : j;
        // Padded block positions are empty. Each real line belongs to one block.
        U lo = v.first[block], hi = v.first[block+1];
        if (q.limit) {
            U skip = lane == 0 && atomicAdd(&w.hits, 0u) >= U(q.limit) && lo > atomicAdd(&w.high, 0u);
            if (__shfl_sync(Full, skip, 0)) continue;
        }
        U local = 0;
        for (U id = lo; id < hi; ++id) {
            size_t off = v.offset[id];
            if (!verify(q, v.text + off, int(v.offset[id+1]-off-1))) continue;
            ++local;
            if (lane == 0 && q.limit) {
                atomicOr(w.bits + id/32, 1u << (id%32));
                atomicOr(w.bits + v.words + id/1024, 1u << ((id/32)%32));
                atomicOr(w.bits + v.words + v.groups + id/32768, 1u << ((id/1024)%32));
            }
        }
        if (lane == 0 && local) {
            if (q.limit) atomicMax(&w.high, hi);
            atomicAdd(&w.hits, local);
        }
    }
}

// Walk only populated ranges in corpus order. The host receives at most 128
// IDs per query/device, regardless of corpus size or matching line count.
__global__ void select_hits(View v, const Query *queries, Work *work, Result *results) {
    Work &w = work[blockIdx.x];
    Result &result = results[blockIdx.x];
    U limit = queries[blockIdx.x].limit;
    if (!limit || !w.hits) {
        result.count = w.hits;
        return;
    }
    U n = 0;
    for (U p = 0; p < v.pages && n < limit; ++p) {
        for (U a = w.bits[v.words+v.groups+p]; a && n < limit; a &= a-1) {
            U g = p*32 + __ffs(a)-1;
            for (U b = w.bits[v.words+g]; b && n < limit; b &= b-1) {
                U i = g*32 + __ffs(b)-1;
                for (U c = w.bits[i]; c && n < limit; c &= c-1)
                    result.ids[n++] = i*32 + __ffs(c)-1;
            }
        }
    }
    result.count = n;
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return cudaGetErrorString(e); } while (0)
struct Device {
    int id;
    cudaStream_t stream = nullptr;
    View v{};
    Query *queries = nullptr;
    Work *work = nullptr;
    Result *results = nullptr;
    Result *host = nullptr;
    U *scratch = nullptr;
    size_t bytes = 0;
    std::vector<const Byte*> lines;
    std::vector<U> lengths;
    std::vector<void*> owned;

    ~Device() {
        cudaSetDevice(id);
        if (stream) cudaStreamSynchronize(stream);
        for (void *p : owned) cudaFree(p);
        if (host) cudaFreeHost(host);
        if (stream) cudaStreamDestroy(stream);
    }
    template<class T> cudaError_t alloc(T *&ptr, size_t n) {
        void *p = nullptr;
        cudaError_t err = cudaMalloc(&p, n*sizeof(T));
        if (err == cudaSuccess) {
            ptr = static_cast<T*>(p);
            owned.push_back(p);
            bytes += n*sizeof(T);
        }
        return err;
    }
};
}

using namespace hisearch;

extern "C" void gpu_free(Device *d) { delete d; }

extern "C" const char *gpu_create(int id, const Source *src, int n, Device **out, size_t *bytes) try {
    CHECK(cudaSetDevice(id));
    std::unique_ptr<Device> owner(new Device{});
    Device &d = *owner;
    d.id = id;
    CHECK(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    View &v = d.v;
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        total += src[i].size;
        v.stripes += (src[i].size + 524287) / 524288;
    }
    v.blocks = v.stripes*64;
    Byte *text;
    Mask *table;
    CHECK(d.alloc(text, total));
    CHECK(d.alloc(table, size_t(v.stripes)*Rows));
    v.text = text;
    v.table = table;
    std::vector<size_t> offsets{0};
    std::vector<U> first{0};
    size_t at = 0;
    for (int i = 0; i < n; ++i) {
        const Source &s = src[i];
        size_t blocks = (s.size+8191)/8192;
        size_t rows = ((blocks+63)/64)*Rows;
        CHECK(cudaMemcpy(text+at, s.data, s.size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(table, s.index+blocks+1, rows*sizeof(Mask), cudaMemcpyHostToDevice));
        table += rows;
        for (size_t b = 0; b < blocks; ++b) {
            const Byte *p = s.data+s.index[b], *end = s.data+s.index[b+1];
            while (p < end) {
                const Byte *lf = static_cast<const Byte*>(memchr(p, '\n', end-p));
                if (!lf || d.lines.size() >= 0x7fffffffu) return "invalid GPU corpus layout";
                d.lines.push_back(p);
                d.lengths.push_back(lf+1-p);
                p = lf+1;
                offsets.push_back(at+(p-s.data));
            }
            first.push_back(d.lines.size());
        }
        while ((first.size()-1)%64) first.push_back(d.lines.size());
        at += s.size;
    }
    size_t *off;
    U *start;
    CHECK(d.alloc(off, offsets.size()));
    CHECK(d.alloc(start, first.size()));
    CHECK(cudaMemcpy(off, offsets.data(), offsets.size()*sizeof(size_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(start, first.data(), first.size()*sizeof(U), cudaMemcpyHostToDevice));
    v.offset = off;
    v.first = start;
    v.words = (d.lines.size()+31)/32;
    v.groups = (v.words+31)/32;
    v.pages = (v.groups+31)/32;
    CHECK(d.alloc(d.scratch, Batch*(v.blocks + v.words + v.groups + v.pages)));
    CHECK(d.alloc(d.queries, Batch));
    CHECK(d.alloc(d.work, Batch));
    CHECK(d.alloc(d.results, Batch));
    CHECK(cudaMallocHost(&d.host, Batch*sizeof(Result)));
    *bytes = d.bytes;
    *out = owner.release();
    return nullptr;
} catch (...) { return "GPU index host allocation failed"; }

extern "C" const char *gpu_search(Device **devices, int n, const Query *queries, int batch,
                                  Range *ranges, uint64_t *counts) {
    if (batch < 1 || batch > Batch) return "invalid batch size";
    Work work[Batch];
    for (int i = 0; i < n; ++i) {
        Device &d = *devices[i];
        CHECK(cudaSetDevice(d.id));
        auto &v = d.v;
        U words = v.words + v.groups + v.pages;
        for (int j = 0; j < batch; ++j)
            work[j] = {d.scratch+j*v.blocks, d.scratch+Batch*v.blocks+j*words, 0, 0, 0};
        CHECK(cudaMemsetAsync(work[0].bits, 0, batch*words*sizeof(U), d.stream));
        CHECK(cudaMemcpyAsync(d.work, work, batch*sizeof(Work), cudaMemcpyHostToDevice, d.stream));
        CHECK(cudaMemcpyAsync(d.queries, queries, batch*sizeof(Query), cudaMemcpyHostToDevice, d.stream));
        filter<<<dim3((v.stripes+3)/4,batch),128,0,d.stream>>>(v,d.queries,d.work);
        scan<<<dim3(std::min(2048u,(v.blocks+3)/4),batch),128,0,d.stream>>>(v,d.queries,d.work);
        select_hits<<<batch,1,0,d.stream>>>(v,d.queries,d.work,d.results);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpyAsync(d.host, d.results, batch*sizeof(Result), cudaMemcpyDeviceToHost, d.stream));
    }
    size_t line_base = 1;
    for (int i = 0; i < n; ++i) {
        Device &d = *devices[i];
        CHECK(cudaSetDevice(d.id));
        CHECK(cudaStreamSynchronize(d.stream));
        for (int j = 0; j < batch; ++j) {
            const Result &r = d.host[j];
            if (!queries[j].limit) {
                counts[j] += r.count;
                continue;
            }
            for (U k = 0; k < r.count && counts[j] < U(queries[j].limit); ++k) {
                U line = r.ids[k];
                if (line >= d.lines.size()) return "invalid GPU result index";
                ranges[j*MaxHits+counts[j]++] = {d.lines[line], d.lengths[line], line_base+line};
            }
        }
        line_base += d.lines.size();
    }
    return nullptr;
}
