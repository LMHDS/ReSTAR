#include <torch/extension.h>

torch::Tensor fused_factorized_dispersion_maxchannel_route_cuda(
    torch::Tensor combined_mean,
    torch::Tensor combined_variance,
    torch::Tensor lower_lse,
    torch::Tensor anchor_norm,
    torch::Tensor u_norm,
    torch::Tensor moment_lambda,
    torch::Tensor log_counts,
    torch::Tensor block_channel,
    double scale,
    double tau,
    double kappa_logit,
    double mass_guard_gamma,
    int64_t query_blocks,
    int64_t heads,
    int64_t factorized_rows,
    int64_t threads,
    bool use_dispersion);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_factorized_dispersion_maxchannel_route",
        &fused_factorized_dispersion_maxchannel_route_cuda,
        "Fused scalar max-channel ECR cost, admission and packed route");
}
