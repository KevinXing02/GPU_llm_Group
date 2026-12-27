// A1 timing framework: nested scopes measured with CUDA events (GPU time) + NVTX ranges (for nsys).
// Included by the instrumented source that instrument.py generates; never edit the baseline by hand.
#pragma once
#include <map>
#include <string>
#include <vector>
#include <nvtx3/nvToolsExt.h>

static std::string prof_dims(int m, int n, int k) {
    return std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
}

struct ProfRec { std::string name; int parent; double flops; cudaEvent_t beg, end; };
struct ProfStat { int calls = 0; double incl_ms = 0, self_ms = 0, flops = 0; };

static bool prof_events_on = false;     // false: NVTX only, i.e. (almost) zero overhead
static std::vector<ProfRec> prof_recs;
static std::vector<cudaEvent_t> prof_pool;
static size_t prof_pool_used = 0;
static int prof_current = -1;

static cudaEvent_t prof_event() {
    if (prof_pool_used == prof_pool.size()) {
        cudaEvent_t e;
        cudaCheck(cudaEventCreate(&e));
        prof_pool.push_back(e);
    }
    cudaEvent_t e = prof_pool[prof_pool_used++];
    cudaCheck(cudaEventRecord(e));
    return e;
}

struct ProfScope {
    int id = -1;
    ProfScope(const std::string& name, double flops = 0) {
        nvtxRangePushA(name.c_str());
        if (!prof_events_on) return;
        id = (int)prof_recs.size();
        // GEMMs are labelled with their caller, e.g. "attention_forward>sgemm 1024x1024x64"
        std::string full = (flops > 0 && prof_current >= 0 && name.rfind("sgemm", 0) == 0)
                         ? prof_recs[prof_current].name + ">" + name : name;
        prof_recs.push_back({full, prof_current, flops, prof_event(), nullptr});
        prof_current = id;
    }
    ~ProfScope() {
        if (id >= 0) {
            prof_recs[id].end = prof_event();
            prof_current = prof_recs[id].parent;
        }
        nvtxRangePop();
    }
};
#define PROF_SCOPE(...) ProfScope prof_scope_(__VA_ARGS__)

// Call after cudaDeviceSynchronize(). self = inclusive time minus the time of direct children.
static std::map<std::string, ProfStat> prof_collect() {
    std::vector<double> incl(prof_recs.size()), child(prof_recs.size(), 0.0);
    for (size_t i = 0; i < prof_recs.size(); i++) {
        float ms;
        cudaCheck(cudaEventElapsedTime(&ms, prof_recs[i].beg, prof_recs[i].end));
        incl[i] = ms;
        if (prof_recs[i].parent >= 0) child[prof_recs[i].parent] += ms;
    }
    std::map<std::string, ProfStat> out;
    for (size_t i = 0; i < prof_recs.size(); i++) {
        ProfStat& s = out[prof_recs[i].name];
        s.calls++; s.incl_ms += incl[i]; s.self_ms += incl[i] - child[i]; 
        // a scope whose GEMM is a nested cuBLAS call must not count the same FLOPs twice
        if (child[i] == 0) s.flops += prof_recs[i].flops;
    }
    prof_recs.clear();
    prof_pool_used = 0;
    prof_current = -1;
    return out;
}

// cuBLAS wrappers: same call, plus a scope that knows the problem size
static cublasStatus_t prof_sgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
        const float* al, const float* A, int lda, const float* B, int ldb, const float* be, float* C, int ldc) {
    PROF_SCOPE("sgemm " + prof_dims(m, n, k), 2.0 * m * n * k);
    return cublasSgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
static cublasStatus_t prof_sgemm_batched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
        const float* al, const float* A, int lda, long long sa, const float* B, int ldb, long long sb,
        const float* be, float* C, int ldc, long long sc, int batch) {
    PROF_SCOPE("sgemm " + prof_dims(m, n, k), 2.0 * m * n * k * batch);
    return cublasSgemmStridedBatched(h, ta, tb, m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}
// the real call, for code that times a group of GEMMs under one scope of its own
static cublasStatus_t prof_raw_sgemm_batched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
        const float* al, const float* A, int lda, long long sa, const float* B, int ldb, long long sb,
        const float* be, float* C, int ldc, long long sc, int batch) {
    return cublasSgemmStridedBatched(h, ta, tb, m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}
#undef cublasSgemm
#undef cublasSgemmStridedBatched
#define cublasSgemm prof_sgemm
#define cublasSgemmStridedBatched prof_sgemm_batched
