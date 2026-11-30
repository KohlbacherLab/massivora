#ifndef OPTIMIZERS_CUH
#define OPTIMIZERS_CUH

#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cmath>
#include <utility>

#include "cuda_kernels.cuh"
#include "bindings.cuh"

/* =========================================================================
 * Optimizer – abstract base class
 * =========================================================================*/
struct Optimizer {
    virtual void step(__half* x_pad, const float* grad_pad) = 0;
    virtual ~Optimizer() = default;
};

/* =========================================================================
 * RMSprop / NAdam
 *
 * Device-side optimizer state structs mirroring the Python RMSprop / NAdam
 * All GPU buffers are stream-ordered
 * (cudaMallocAsync / cudaFreeAsync on the null stream).
 * =========================================================================*/
struct RMSprop : Optimizer {
    float* x_fp32;
    float* square_avg;
    float* grad_avg;
    float* momentum_buf;
    int    n_params;
    int    param_blks;
    float  lr, alpha, eps, weight_decay, momentum;
    int    centered;
    cudaStream_t stream_;

    RMSprop(const __half* x_pad_init, int n,
                float lr_, float alpha_, float eps_,
                float wd_,  float mom_,  int cent_,
                cudaStream_t stream = 0)
        : n_params(n), param_blks((n + 255) / 256),
          lr(lr_), alpha(alpha_), eps(eps_),
          weight_decay(wd_), momentum(mom_), centered(cent_),
          stream_(stream)
    {
        cudaMallocAsync(&x_fp32,       (size_t)n * sizeof(float), stream_);
        cudaMallocAsync(&square_avg,   (size_t)n * sizeof(float), stream_);
        cudaMallocAsync(&grad_avg,     (size_t)n * sizeof(float), stream_);
        cudaMallocAsync(&momentum_buf, (size_t)n * sizeof(float), stream_);
        /* initialise x_fp32 from the fp16 working buffer */
        half2float_copy<<<param_blks, 256, 0, stream_>>>(x_pad_init, x_fp32, n);
        /* zero running statistics */
        cudaMemsetAsync(square_avg,   0, (size_t)n * sizeof(float), stream_);
        cudaMemsetAsync(grad_avg,     0, (size_t)n * sizeof(float), stream_);
        cudaMemsetAsync(momentum_buf, 0, (size_t)n * sizeof(float), stream_);
    }

    /* One optimizer step: update x_fp32 then write fp16 back to x_pad */
    void step(__half* x_pad, const float* grad_pad) override {
        RMSprop_step<<<param_blks, 256, 0, stream_>>>(
            x_fp32, grad_pad,
            square_avg, grad_avg, momentum_buf,
            n_params, lr, alpha, eps, weight_decay, momentum, centered
        );
        float2half_copy<<<param_blks, 256, 0, stream_>>>(x_fp32, x_pad, n_params);
    }

    ~RMSprop() {
        cudaFreeAsync(x_fp32,       stream_);
        cudaFreeAsync(square_avg,   stream_);
        cudaFreeAsync(grad_avg,     stream_);
        cudaFreeAsync(momentum_buf, stream_);
    }
};

struct NAdam : Optimizer {
    float* x_fp32;
    float* exp_avg;
    float* exp_avg_sq;
    float* mu_product;       /* scalar (1,) – product of all μ_t so far */
    int    n_params;
    int    param_blks;
    int    step_counter;
    float  lr, beta1, beta2, eps, weight_decay, momentum_decay;
    cudaStream_t stream_;

    NAdam(const __half* x_pad_init, int n,
              float lr_, float b1_, float b2_, float eps_,
              float wd_,  float md_,
              cudaStream_t stream = 0)
        : n_params(n), param_blks((n + 255) / 256),
          step_counter(0),
          lr(lr_), beta1(b1_), beta2(b2_), eps(eps_),
          weight_decay(wd_), momentum_decay(md_),
          stream_(stream)
    {
        cudaMallocAsync(&x_fp32,     (size_t)n * sizeof(float), stream_);
        cudaMallocAsync(&exp_avg,    (size_t)n * sizeof(float), stream_);
        cudaMallocAsync(&exp_avg_sq, (size_t)n * sizeof(float), stream_);
        cudaMallocAsync(&mu_product, sizeof(float),             stream_);
        half2float_copy<<<param_blks, 256, 0, stream_>>>(x_pad_init, x_fp32, n);
        cudaMemsetAsync(exp_avg,    0, (size_t)n * sizeof(float), stream_);
        cudaMemsetAsync(exp_avg_sq, 0, (size_t)n * sizeof(float), stream_);
        fill_scalar_float<<<1, 1, 0, stream_>>>(mu_product, 1.0f);  /* mu_product = 1 */
    }

    void step(__half* x_pad, const float* grad_pad) override {
        ++step_counter;
        NAdam_step<<<param_blks, 256, 0, stream_>>>(
            x_fp32, grad_pad,
            exp_avg, exp_avg_sq, mu_product,
            step_counter, n_params,
            lr, beta1, beta2, eps, weight_decay, momentum_decay
        );
        float2half_copy<<<param_blks, 256, 0, stream_>>>(x_fp32, x_pad, n_params);
    }

    ~NAdam() {
        cudaFreeAsync(x_fp32,     stream_);
        cudaFreeAsync(exp_avg,    stream_);
        cudaFreeAsync(exp_avg_sq, stream_);
        cudaFreeAsync(mu_product, stream_);
    }
};


#endif
