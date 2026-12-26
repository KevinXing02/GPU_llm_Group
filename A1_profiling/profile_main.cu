// Profiling driver: runs N training steps of the instrumented GPT-2 and writes CSV files.
// usage: profile_gpt2 -b 4 -t 1024 -n 20 -w 5 -p 1 -o out/prefix
//   -p 0  clean step timing (NVTX only)     -> <prefix>_steps.csv
//   -p 1  per-operation GPU time by events  -> <prefix>_steps.csv and <prefix>_ops.csv
//   -w    warm-up steps: executed, written with warmup=1, ignored by the analysis
#define TESTING
#include "instrumented.cu"

int main(int argc, char* argv[]) {
    int B = 4, T = 1024, steps = 20, warmup = 5, events = 0;
    std::string out = "profile";
    const char* data = "dev/data/tinyshakespeare/tiny_shakespeare_train.bin";
    for (int i = 1; i + 1 < argc; i += 2) {
        switch (argv[i][1]) {
            case 'b': B = atoi(argv[i+1]); break;
            case 't': T = atoi(argv[i+1]); break;
            case 'n': steps = atoi(argv[i+1]); break;
            case 'w': warmup = atoi(argv[i+1]); break;
            case 'p': events = atoi(argv[i+1]); break;
            case 'o': out = argv[i+1]; break;
            case 'i': data = argv[i+1]; break;
            default: fprintf(stderr, "unknown option %s\n", argv[i]); return 1;
        }
    }
    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, 0));
    cublasCheck(cublasCreate(&cublas_handle));
    // Always plain FP32 (no TF32), so newer GPUs run the same arithmetic as the T4
    cublasCheck(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH));

    GPT2 model;
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");
    DataLoader loader;
    dataloader_init(&loader, data, B, T, 0, 1, 0); // no shuffle: every run sees the same batches

    FILE* fs = fopenCheck((out + "_steps.csv").c_str(), "w");
    fprintf(fs, "step,warmup,loss,ms,tok_per_s\n");
    FILE* fo = events ? fopenCheck((out + "_ops.csv").c_str(), "w") : NULL;
    if (fo) fprintf(fo, "step,op,calls,incl_ms,self_ms,gflop\n");

    prof_events_on = events != 0;
    for (int step = 0; step < warmup + steps; step++) {
        struct timespec t0, t1;
        dataloader_next_batch(&loader);
        cudaCheck(cudaDeviceSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t0);
        {
            PROF_SCOPE(step == warmup + steps - 1 ? "last_step" : "step"); // ncu profiles only last_step
            gpt2_forward(&model, loader.inputs, loader.targets, B, T);
            gpt2_zero_grad(&model);
            gpt2_backward(&model);
            gpt2_update(&model, 3e-4f, 0.9f, 0.999f, 1e-8f, 0.0f, step + 1);
        }
        cudaCheck(cudaDeviceSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        fprintf(fs, "%d,%d,%.6f,%.4f,%.1f\n", step, step < warmup, model.mean_loss, ms, B * T / ms * 1e3);
        printf("step %3d%s loss %.4f  %.2f ms\n", step, step < warmup ? " (warm-up)" : "", model.mean_loss, ms);
        if (events) {
            for (auto& kv : prof_collect()) {
                if (step >= warmup)
                    fprintf(fo, "%d,%s,%d,%.6f,%.6f,%.6f\n", step, kv.first.c_str(), kv.second.calls,
                            kv.second.incl_ms, kv.second.self_ms, kv.second.flops / 1e9);
            }
        }
    }
    size_t free_b, total_b;
    cudaCheck(cudaMemGetInfo(&free_b, &total_b));
    printf("device: %s\nmemory used on device: %.0f MiB of %.0f MiB\n", prop.name,
           (total_b - free_b) / 1048576.0, total_b / 1048576.0);
    fclose(fs);
    if (fo) fclose(fo);
    dataloader_free(&loader);
    gpt2_free(&model);
    cublasCheck(cublasDestroy(cublas_handle));
    return 0;
}
