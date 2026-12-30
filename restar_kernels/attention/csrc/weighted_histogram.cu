#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

template <int NBINS>
__global__ void fused_factorized_maxchannel_route_kernel(
    const at::BFloat16* __restrict__ combined_mean,
    const at::BFloat16* __restrict__ combined_variance,
    const float* __restrict__ lower_lse,
    const float* __restrict__ anchor_norm,
    const float* __restrict__ u_norm,
    const float* __restrict__ moment_lambda,
    const float* __restrict__ log_counts,
    const int32_t* __restrict__ block_channel,
    int32_t* __restrict__ packed,
    int query_blocks,
    int key_blocks,
    int heads,
    int rows,
    int words,
    float scale,
    float tau,
    float kappa_logit,
    float mass_guard_gamma,
    bool use_dispersion,
    int kv_heads) {
  // Scalar admission for max(global ECR, source-conditional ECR).  Computing
  // both risks preserves source protection, while a single conservative budget
  // removes the vector histogram/refinement state from the production CTA.
  extern __shared__ unsigned char shared_bytes[];
  float* cached_cost = reinterpret_cast<float*>(shared_bytes);
  uint16_t* bins = reinterpret_cast<uint16_t*>(cached_cost + key_blocks);
  uintptr_t cursor = reinterpret_cast<uintptr_t>(bins + key_blocks);
  cursor = (cursor + 3u) & ~uintptr_t(3u);
  float* histogram = reinterpret_cast<float*>(cursor);
  float* reduce_value = histogram + NBINS;
  int* reduce_index = reinterpret_cast<int*>(reduce_value + blockDim.x);
  float* remaining = reinterpret_cast<float*>(reduce_index + blockDim.x);
  uint32_t* approximate_words = reinterpret_cast<uint32_t*>(remaining + 1);

  const int route = blockIdx.x;
  const int tid = threadIdx.x;
  const int batch_head = route / query_blocks;
  const int query_block = route - batch_head * query_blocks;
  const int combined_stride = 2 * key_blocks;
  const int combined_offset = route * combined_stride;

  float local_max = -INFINITY;
  int local_index = key_blocks;
  for (int block = tid; block < key_blocks; block += blockDim.x) {
    const int owner = block_channel[block];
    float scalar_cost = 0.0f;
    if (owner > 0 && owner < rows) {
      const float mean_logit =
          static_cast<float>(combined_mean[combined_offset + block]) * scale
          + log_counts[block];
      const float mean_moment = static_cast<float>(
          combined_mean[combined_offset + key_blocks + block]) * scale;
      float upper_logit = mean_logit;
      float moment_rms2 = mean_moment * mean_moment;
      if (use_dispersion) {
        const float variance_logit = fmaxf(static_cast<float>(
            combined_variance[combined_offset + block]), 0.0f);
        const float variance_moment = fmaxf(static_cast<float>(
            combined_variance[combined_offset + key_blocks + block]), 0.0f);
        upper_logit += kappa_logit * sqrtf(variance_logit) * scale;
        moment_rms2 += variance_moment * scale * scale;
      }
      const float moment_rms = sqrtf(moment_rms2);
      const int batch = batch_head / heads;
      const int head = batch_head - batch * heads;
      const int repeats = heads / kv_heads;
      const int metadata_head = head / repeats;
      const int metadata_offset =
          (batch * kv_heads + metadata_head) * key_blocks + block;
      const float action = u_norm[metadata_offset];
      const float eigenvalue = moment_lambda[metadata_offset];
      const float global_lse = lower_lse[route * rows];
      const float owner_lse = lower_lse[route * rows + owner];
      const float global_probability = fminf(expf(
          upper_logit - global_lse), 1.0f);
      const float global_cost =
          global_probability * moment_rms * action
              / anchor_norm[route * rows]
          + tau * 0.5f * global_probability * moment_rms2 * eigenvalue
          + mass_guard_gamma * tau * global_probability;
      const float owner_probability = fminf(expf(
          upper_logit - owner_lse), 1.0f);
      const float owner_cost =
          owner_probability * moment_rms * action
              / anchor_norm[route * rows + owner]
          + tau * 0.5f * owner_probability * moment_rms2 * eigenvalue
          + mass_guard_gamma * tau * owner_probability;
      scalar_cost = fmaxf(global_cost, owner_cost);
      if (scalar_cost > local_max ||
          (scalar_cost == local_max && block < local_index)) {
        local_max = scalar_cost;
        local_index = block;
      }
    }
    cached_cost[block] = scalar_cost;
  }
  reduce_value[tid] = local_max;
  reduce_index[tid] = local_index;
  for (int index = tid; index < NBINS; index += blockDim.x) {
    histogram[index] = 0.0f;
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float rhs = reduce_value[tid + stride];
      const int rhs_index = reduce_index[tid + stride];
      if (rhs > reduce_value[tid] ||
          (rhs == reduce_value[tid] && rhs_index < reduce_index[tid])) {
        reduce_value[tid] = rhs;
        reduce_index[tid] = rhs_index;
      }
    }
    __syncthreads();
  }
  const float high = fmaxf(reduce_value[0], 1.0e-20f);
  const float floor_value = high * 0x1p-32f;
  const int force_exact = reduce_index[0];

  for (int block = tid; block < key_blocks; block += blockDim.x) {
    const bool candidate = block_channel[block] > 0 &&
                           block_channel[block] < rows;
    int bucket = 0;
    if (candidate) {
      const float normalized = fmaxf(cached_cost[block], floor_value) / high;
      bucket = __float2int_rd((log2f(normalized) + 32.0f) *
                              (float(NBINS - 1) / 32.0f));
      bucket = max(0, min(bucket, NBINS - 1));
      atomicAdd(histogram + bucket, cached_cost[block]);
    }
    bins[block] = static_cast<uint16_t>(bucket);
  }
  __syncthreads();

  if (tid == 0) {
    float cumulative = 0.0f;
    int cutoff = -1;
    float used = 0.0f;
    for (int bucket = 0; bucket < NBINS; ++bucket) {
      cumulative += histogram[bucket];
      if (cumulative <= tau) {
        cutoff = bucket;
        used = cumulative;
      }
    }
    reduce_index[0] = cutoff;
    remaining[0] = fmaxf(tau - used, 0.0f);
  }
  for (int word = tid; word < words; word += blockDim.x) {
    approximate_words[word] = 0u;
  }
  __syncthreads();

  const int cutoff = reduce_index[0];
  for (int block = tid; block < key_blocks; block += blockDim.x) {
    const bool candidate = block_channel[block] > 0 &&
                           block_channel[block] < rows;
    if (candidate && block != force_exact && int(bins[block]) <= cutoff) {
      atomicOr(approximate_words + block / 32, 1u << (block & 31));
    }
  }
  __syncthreads();

  // Refine the one boundary bin with a deterministic warp prefix.
  if (tid < 32) {
    const int lane = tid;
    constexpr unsigned FULL = 0xffffffffu;
    float budget_left = remaining[0];
    for (int base = 0; base < key_blocks; base += 32) {
      const int block = base + lane;
      const bool valid = block < key_blocks;
      const bool candidate = valid && block_channel[block] > 0 &&
                             block_channel[block] < rows;
      const uint32_t bit = 1u << lane;
      const bool already = valid &&
          ((approximate_words[base / 32] & bit) != 0u);
      const bool boundary = candidate && !already && block != force_exact &&
                            int(bins[block]) <= cutoff + 1;
      float prefix = boundary ? cached_cost[block] : 0.0f;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const float previous = __shfl_up_sync(FULL, prefix, offset);
        if (lane >= offset) prefix += previous;
      }
      const bool accepted = boundary && prefix <= budget_left;
      const unsigned accepted_mask = __ballot_sync(FULL, accepted);
      if (lane == 0) approximate_words[base / 32] |= accepted_mask;
      float spent = accepted ? cached_cost[block] : 0.0f;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const float previous = __shfl_up_sync(FULL, spent, offset);
        if (lane >= offset) spent += previous;
      }
      if (lane == 31) budget_left = fmaxf(budget_left - spent, 0.0f);
      budget_left = __shfl_sync(FULL, budget_left, 31);
    }
    if (lane == 0) remaining[0] = budget_left;
  }
  __syncthreads();

  const int batch = batch_head / heads;
  const int head = batch_head - batch * heads;
  const int output_base =
      ((batch * query_blocks + query_block) * heads + head) * words;
  for (int word = tid; word < words; word += blockDim.x) {
    const int left = key_blocks - word * 32;
    const uint32_t valid = left >= 32 ? 0xffffffffu
                                      : (left <= 0 ? 0u : ((1u << left) - 1u));
    packed[output_base + word] =
        static_cast<int32_t>((~approximate_words[word]) & valid);
  }
}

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
    int64_t threads_requested,
    bool use_dispersion) {
  TORCH_CHECK(combined_mean.is_cuda() && combined_variance.is_cuda() &&
              lower_lse.is_cuda() && anchor_norm.is_cuda() &&
              u_norm.is_cuda() && moment_lambda.is_cuda() &&
              log_counts.is_cuda() && block_channel.is_cuda(),
              "inputs must be CUDA tensors");
  TORCH_CHECK(combined_mean.scalar_type() == torch::kBFloat16 &&
              combined_variance.scalar_type() == torch::kBFloat16,
              "combined tensors must be BF16");
  TORCH_CHECK(lower_lse.scalar_type() == torch::kFloat32 &&
              anchor_norm.scalar_type() == torch::kFloat32 &&
              u_norm.scalar_type() == torch::kFloat32 &&
              moment_lambda.scalar_type() == torch::kFloat32 &&
              log_counts.scalar_type() == torch::kFloat32,
              "selector metadata must be FP32");
  TORCH_CHECK(block_channel.scalar_type() == torch::kInt32,
              "block_channel must be INT32");
  TORCH_CHECK(combined_mean.is_contiguous() &&
              combined_variance.is_contiguous() && lower_lse.is_contiguous() &&
              anchor_norm.is_contiguous() && u_norm.is_contiguous() &&
              moment_lambda.is_contiguous() && log_counts.is_contiguous() &&
              block_channel.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(combined_mean.dim() == 4 &&
              combined_mean.sizes() == combined_variance.sizes() &&
              combined_mean.size(1) == heads &&
              combined_mean.size(2) == query_blocks &&
              combined_mean.size(3) % 2 == 0, "route shape mismatch");
  const int rows = static_cast<int>(factorized_rows);
  TORCH_CHECK(rows >= 2 && rows <= 8, "factorized_rows must be in [2,8]");
  const int batch = combined_mean.size(0);
  const int key_blocks = combined_mean.size(3) / 2;
  const int routes = batch * static_cast<int>(heads) *
                     static_cast<int>(query_blocks);
  TORCH_CHECK(lower_lse.numel() == routes * rows &&
              anchor_norm.numel() == routes * rows,
              "factorized LSE/anchor shape mismatch");
  TORCH_CHECK(u_norm.dim() == 3 && moment_lambda.sizes() == u_norm.sizes(),
              "scalar metadata must have shape [B,Hkv,N]");
  const int kv_heads = u_norm.size(1);
  TORCH_CHECK(kv_heads > 0 && heads % kv_heads == 0,
              "query heads must be divisible by scalar-metadata heads");
  TORCH_CHECK(u_norm.numel() == batch * kv_heads * key_blocks &&
              moment_lambda.numel() == batch * kv_heads * key_blocks &&
              log_counts.numel() == key_blocks &&
              block_channel.numel() == key_blocks,
              "selector metadata shape mismatch");
  const int words = (key_blocks + 31) / 32;
  auto packed = torch::empty({batch, query_blocks, heads, words},
      combined_mean.options().dtype(torch::kInt32));
  const int threads = static_cast<int>(threads_requested);
  TORCH_CHECK(threads == 128 || threads == 256,
              "admission threads must be 128 or 256");
  const size_t shared = key_blocks * sizeof(float)
      + key_blocks * sizeof(uint16_t) + 3 + 256 * sizeof(float)
      + threads * (sizeof(float) + sizeof(int)) + sizeof(float)
      + words * sizeof(uint32_t);
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      fused_factorized_maxchannel_route_kernel<256>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(shared)));
  fused_factorized_maxchannel_route_kernel<256><<<
      routes, threads, shared, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const at::BFloat16*>(
          combined_mean.data_ptr<at::BFloat16>()),
      reinterpret_cast<const at::BFloat16*>(
          combined_variance.data_ptr<at::BFloat16>()),
      lower_lse.data_ptr<float>(), anchor_norm.data_ptr<float>(),
      u_norm.data_ptr<float>(), moment_lambda.data_ptr<float>(),
      log_counts.data_ptr<float>(), block_channel.data_ptr<int32_t>(),
      packed.data_ptr<int32_t>(), static_cast<int>(query_blocks), key_blocks,
      static_cast<int>(heads), rows, words, static_cast<float>(scale),
      static_cast<float>(tau), static_cast<float>(kappa_logit),
      static_cast<float>(mass_guard_gamma), use_dispersion,
      kv_heads);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}
