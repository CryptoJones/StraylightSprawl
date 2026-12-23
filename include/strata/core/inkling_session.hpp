// include/strata/core/inkling_session.hpp - Single-GPU (CUDA0) Inkling 2 Mini decode/session driver.
//
// Wires S3 (`inkling_ops.hpp`) and S4 (`inkling_attn.hpp`) into the 24-physical-block, 48-logical-visit
// (`0..5`, `(6..17)x3`, `18..23`) Inkling 2 Mini schedule matching docs/INKLING2_NATIVE_DESIGN.md §1.2/§2 and
// pinned llama.cpp src/models/inkling2.cpp / inkling2-loop.cpp.
//
// Scope for S5/S6: single-token / small-batch (`1 <= n_tokens <= 8`) CUDA0 decode with optional
// `ForeignExperts` helper offload (`NVFP4 + SITU + companion .scale` or `Q8_0`) and host-mmap MoE fallback.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/foreign_experts.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/inkling_attn.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

/// One visit in the 48-visit execution schedule of a 24-block looped `inkling2_loop` backbone.
struct InklingVisit {
    int32_t index = 0;        ///< Logical step index [0, n_visits)
    int32_t physical = 0;     ///< Physical block [0, n_phys) providing shared weights
    int32_t cache_slot = 0;   ///< Logical KV/shortconv state slot (`6..17` / `24..35` / `36..47` across passes)
    int32_t pass = -1;        ///< -1 outside loop core, 0..loop_count-1 inside loop core
    int32_t core_index = -1;  ///< Offset within `[loop_start, loop_end)` or -1
    bool in_core = false;
    bool message = false;     ///< True for loop passes `pass > 0`
    bool is_swa = true;
};

/// Optional `ForeignExperts` worker configuration for offloading Inkling NVFP4 and Q8_0 MoE experts.
struct InklingHelperConfig {
    std::shared_ptr<HelperWorkerLibrary> library;
    int device = 0;
    int max_slots = 0;  ///< <= 0: auto-fit NVFP4/Q8_0 experts leaving >= 512 MiB free on helper device; > 0: explicit cap
    std::string label = "HELPER0";
};

/// Optional primary CUDA0 expert cache configuration (hot loop-core experts evaluated locally without a
/// helper roundtrip, using routing-history admission/replacement or an optional static STRP profile).
struct InklingPrimaryConfig {
    int max_slots = 0;           ///< 0 = disabled, < 0 = auto-fit leaving >= reserve_mib free on CUDA0, > 0 = cap
    int reserve_mib = 512;       ///< CUDA0 VRAM headroom to preserve when auto-sizing
    int adapt_every = 4;         ///< Run adaptive routing-history replacement every N forward calls (0 = static/admit-only)
    int adapt_swaps = 64;        ///< Maximum adaptive swaps per adaptation step
    float adapt_decay = 0.7f;    ///< Decay factor applied to routing heat at each adaptation step
    float adapt_min_gain = 1.5f; ///< Minimum heat lead required to swap a cold resident expert out
    std::string profile_path;    ///< Optional static STRP expert profile for initial placement
    bool include_non_loop = false; ///< Allow non-loop NVFP4 blocks when slots exceed loop-core capacity (or auto)
    bool include_q8_0 = false;   ///< Allow Q8_0 blocks in CUDA0 primary cache when slots permit
};

enum class InklingLogitsMode {
    All,       ///< Compute and return logits for every token in the batch (`n_tokens * vocab_unpadded`)
    LastOnly,  ///< Compute and return logits only for the last token (`vocab_unpadded`)
    None,      ///< Skip the output head completely (used for intermediate prefill chunks)
};

/// Single-GPU (CUDA0) `inkling2_loop` decode session, with optional `ForeignExperts` MoE offload.
class InklingSession {
public:
    InklingSession();
    ~InklingSession();
    InklingSession(const InklingSession&) = delete;
    InklingSession& operator=(const InklingSession&) = delete;

    /// Open `gguf_path`, validate `inkling2_loop` metadata/tensor shapes, upload dense weights to CUDA0, and
    /// allocate KV pools + `(3, n_sconv_channels)` shortconv state across all logical visits.
    /// `max_context`: full-attention KV capacity in cells per full slot.
    /// `swa_kv_cap`: SWA ring capacity in cells per SWA slot (`<= 0` defaults to `sliding_window + 8`).
    /// `kv_q8`: false = FP16 KV storage, true = grouped-64 INT8 `kv_q8` KV storage.
    bool open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
              std::string& err, int max_batch = 8);
    bool open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
              std::string& err, int max_batch, const InklingHelperConfig* helper);
    bool open(const std::string& gguf_path, int64_t max_context, int64_t swa_kv_cap, bool kv_q8,
              std::string& err, int max_batch, const InklingHelperConfig* helper,
              const InklingPrimaryConfig* primary);
    void close();

    /// Reset sequence position to 0 and zero every slot's shortconv history ring on `stream`.
    bool reset(std::string& err, void* stream = nullptr);

    /// Decode `n_tokens` (`1 <= n_tokens <= max_batch`) consecutive tokens starting at sequence position
    /// `pos0`, returning `n_tokens * vocab_unpadded` softcapped F32 logits in `logits_out`.
    bool forward_tokens(const int32_t* tokens, int n_tokens, int64_t pos0, std::vector<float>& logits_out,
                        std::string& err, void* stream = nullptr);
    bool forward_tokens_mode(const int32_t* tokens, int n_tokens, int64_t pos0, std::vector<float>& logits_out,
                             InklingLogitsMode logits_mode, std::string& err, void* stream = nullptr);

    const ModelGeometry& geometry() const { return geom_; }
    const std::vector<InklingVisit>& visits() const { return visits_; }
    const strata::GgufFile* gguf() const { return gguf_.get(); }
    const ForeignExperts* foreign_experts() const { return foreign_.get(); }
    int max_batch() const { return max_batch_; }
    int64_t moe_primary_evals() const { return primary_expert_evals_; }
    int64_t moe_helper_evals() const { return helper_expert_evals_; }
    int64_t moe_cpu_fallback_evals() const { return cpu_expert_evals_; }
    int64_t primary_resident() const { return primary_resident_count_; }
    int64_t primary_capacity() const { return primary_cache_.slots(); }
    int64_t primary_swaps() const { return primary_swaps_; }
    double primary_cache_gib() const { return primary_cache_.gib(); }
    double ms_dense_attn() const { return ms_dense_attn_; }
    double ms_moe_primary() const { return ms_moe_primary_; }
    double ms_moe_helper() const { return ms_moe_helper_; }
    double ms_moe_cpu() const { return ms_moe_cpu_; }
    double ms_head() const { return ms_head_; }

    /// Build the ordered visit schedule for `g` (exposed for schedule verification in tests).
    static std::vector<InklingVisit> build_visit_schedule(const ModelGeometry& g);

private:
    struct DevTensor {
        void* dev = nullptr;
        uint32_t type = 0;   ///< ggml_type ID (0=F32, 8=Q8_0, 30=BF16, ...)
        int64_t ne0 = 0;
        int64_t ne1 = 0;
    };

    struct PhysBlockWeights {
        bool is_swa = true;
        DevTensor attn_q, attn_k, attn_v, attn_output, attn_gate, attn_rel;
        DevTensor attn_q_clip, attn_sink_proj, attn_rel_bias, attn_rel_clip;
        DevTensor attn_k_conv, attn_v_conv, attn_post_conv, ffn_post_conv;
        DevTensor ffn_res_query, ffn_norm, ffn_gate_inp, exp_probs_b;
        DevTensor attn_norm;
        DevTensor attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm;
        DevTensor attn_k_conv_proj, attn_v_conv_proj;
        DevTensor attn_res_query;
        // Loop controllers (present only when physical block is inside `[loop_start, loop_end)`):
        DevTensor loop_msg_query;
        DevTensor loop_ctrl_down[4];
        DevTensor loop_ctrl_gain[4];
        DevTensor loop_ctrl_forget[4];
        // Host mmap expert views (single-GPU CPU expert slice for S5):
        const TensorInfo* ffn_gate_up_exps = nullptr;
        const TensorInfo* ffn_gate_up_exps_scale = nullptr;
        const TensorInfo* ffn_down_exps = nullptr;
        const TensorInfo* ffn_down_exps_scale = nullptr;
    };

    bool upload_tensor(const char* name, DevTensor& out, std::string& err);
    bool linear_gpu(const DevTensor& w, const float* x, float* y, int n_tokens, std::string& err, void* stream);
    bool build_expert_blob(int32_t phys_block, int32_t expert, std::vector<uint8_t>& dst, std::string& err) const;
    bool build_expert_blob_into(int32_t phys_block, int32_t expert, uint8_t* dst, size_t dst_bytes,
                                std::string& err) const;
    bool admit_primary_expert(int32_t phys_block, int32_t expert, void* stream, std::string& err);
    bool adapt_primary_cache(void* stream, std::string& err);
    bool eval_moe(const PhysBlockWeights& pb, int32_t phys_block, int n_tokens, void* stream, std::string& err,
                  bool moe_in_staged = false);
    bool eval_moe_cpu(const PhysBlockWeights& pb, int n_tokens, const std::vector<uint8_t>& skip_mask,
                      std::string& err);

    std::unique_ptr<strata::GgufFile> gguf_;
    ModelGeometry geom_;
    kernels::InklingAttnConfig attn_cfg_;
    std::vector<InklingVisit> visits_;
    std::unique_ptr<ForeignExperts> foreign_;
    int64_t primary_expert_evals_ = 0;
    int64_t helper_expert_evals_ = 0;
    int64_t cpu_expert_evals_ = 0;

    // Primary CUDA0 expert cache state
    ExpertCache primary_cache_;
    bool primary_active_ = false;
    int adapt_every_ = 0;
    int adapt_swaps_ = 64;
    float adapt_decay_ = 0.7f;
    float adapt_min_gain_ = 1.5f;
    int64_t forward_calls_ = 0;
    int64_t primary_resident_count_ = 0;
    int64_t primary_swaps_ = 0;
    std::vector<int32_t> primary_res_;
    std::vector<int64_t> block_slot_bytes_;
    std::vector<std::vector<int32_t>> layer_free_slots_;
    std::vector<std::vector<int32_t>> layer_resident_experts_;
    std::vector<int32_t> layer_slot_quotas_;  // Original slot quota per layer (for reset)
    std::vector<int32_t> layer_slot_starts_;  // Starting slot index per layer (for reset)
    std::vector<float> expert_heat_;
    std::vector<std::pair<int32_t, int32_t>> primary_profile_;
    float* d_primary_hidden_ = nullptr;
    float* d_primary_out_rows_ = nullptr;
    float* d_moe_extra_ = nullptr;
    uint8_t* h_stage_blob_ = nullptr;
    size_t h_stage_blob_bytes_ = 0;

    double ms_dense_attn_ = 0.0;
    double ms_moe_primary_ = 0.0;
    double ms_moe_helper_ = 0.0;
    double ms_moe_cpu_ = 0.0;
    double ms_head_ = 0.0;

    struct CpuPool;
    std::unique_ptr<CpuPool> cpu_pool_;

    int max_batch_ = 8;
    int split_chunks_ = 16;
    bool kv_q8_ = false;
    int64_t max_context_ = 0;
    int64_t swa_kv_cap_ = 0;

    // Owned GPU allocations freed in close()
    std::vector<void*> dev_allocs_;
    void* own_stream_ = nullptr;

    // Root tensors on CUDA0 (token_embd kept in host mmap)
    const TensorInfo* token_embd_host_ = nullptr;
    DevTensor tok_norm_, output_, output_norm_, output_res_query_;
    std::vector<PhysBlockWeights> blocks_;

    // Per-visit recurrent & KV state
    std::vector<float*> conv_rings_;
    std::vector<kernels::InklingKvSlot> kv_slots_;

    // Scratch & residual stream buffers
    float* d_cur_ = nullptr;
    float* d_inpSA_ = nullptr;
    float* d_ffn_inp_ = nullptr;
    float* d_prelude_ = nullptr;
    float* d_bank_out_ = nullptr;
    float* d_in_[3] = {};
    float* d_messages_ = nullptr;
    float* d_ctrl_g_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_r_ = nullptr;
    float* d_k_dyn_ = nullptr;
    float* d_v_dyn_ = nullptr;
    float* d_sinks_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_proj_ = nullptr;
    float* d_attn_scratch_ = nullptr;
    float* d_router_logits_ = nullptr;
    int32_t* d_router_ids_ = nullptr;
    float* d_router_w_ = nullptr;
    float* d_moe_out_ = nullptr;
    float* d_logits_padded_ = nullptr;
    void* d_q8_1_scratch_ = nullptr;
    size_t q8_1_scratch_bytes_ = 0;
    int64_t* d_pos_ = nullptr;
    const float** d_state_ptrs_ = nullptr;

    std::vector<float*> d_block_bufs_;
    std::vector<float*> d_bank_bufs_;

    // Reusable host scratch buffers (avoid per-token heap churn)
    std::vector<float> h_embd_, h_moe_in_, h_moe_out_, h_rw_, h_expert_w_, h_logits_full_, h_helper_rows_;
    std::vector<float> h_helper_sum_;    // reduced helper rows (n_tok * n_embd) when the worker reduces
    std::vector<int32_t> h_rids_;
    std::vector<uint8_t> h_skip_mask_;
    std::vector<const float*> h_mix_states_;
};

struct InklingPrefillStats {
    int64_t prompt_tokens = 0;
    int64_t chunks = 0;
    int chunk_size = 8;
    double ms_total = 0.0;
    double tok_per_sec = 0.0;
    int64_t primary_evals = 0;
    int64_t helper_evals = 0;
    int64_t cpu_evals = 0;
};

/// Batched prefill driver for prompts of any length (especially `n_tokens > 8`): processes chunks of up to
/// `chunk_size` (`<= session.max_batch()`, max 8) tokens continuously through `session` without re-opening or
/// resetting between chunks. When `all_logits` is false (default), skips the output head on intermediate chunks
/// and returns only the last prompt token's `[vocab_unpadded]` logits.
bool inkling_prefill(InklingSession& session, const int32_t* tokens, int64_t n_tokens, int64_t pos0,
                     std::vector<float>& logits_out, std::string& err, InklingPrefillStats* stats = nullptr,
                     int chunk_size = 8, bool all_logits = false, void* stream = nullptr);

}  // namespace strata::core
