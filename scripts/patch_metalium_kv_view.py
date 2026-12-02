#!/usr/bin/env python3
"""Patch llama-tt Metalium: fix KV view realize + enable SET_ROWS."""
from pathlib import Path
import sys

path = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/jake/src/llama-tt/ggml/src/ggml-metalium/ggml-metalium.cpp")
text = path.read_text()

old_view = """        // Flat (contiguous) view of a multi-dimensional parent whose generic per-dim step degenerated to 0
        else if(ggml_is_contiguous(tensor) &&
                std::any_of(step.begin(), step.end(), [](uint32_t s){ return s == 0; })) {
            const auto pshape = parent->logical_shape();
            const uint32_t Cc = pshape[-1];
            const uint32_t off_e = (uint32_t)(offset / ggml_type_size(src0->type));
            const uint32_t len_e = (uint32_t)ggml_nelements(tensor);
            GGML_ASSERT(Cc != 0 && off_e % Cc == 0 && len_e % Cc == 0 &&
                "metalium: contiguous view not aligned to parent row width (unsupported)");
            const uint32_t r0 = off_e / Cc;
            const uint32_t r1 = r0 + len_e / Cc;
            std::array<uint32_t, GGML_MAX_DIMS> start{0, 0, r0, 0};
            std::array<uint32_t, GGML_MAX_DIMS> end{pshape[0], pshape[1], r1, Cc};
            std::array<uint32_t, GGML_MAX_DIMS> step = {1, 1, 1, 1};
            ttnn::Tensor tmp = ggml_metalium_narrow_single_dim_or_slice(*parent, start, end, step);
            res = reshape_tt_tensor_into_ggml(tmp, tensor);
        }
        // The fast path, this is what TTNN is designed for (direct slicing)
        else {
            res = ggml_metalium_narrow_single_dim_or_slice(*parent, start, end, step);
        }"""

new_view = """        // Flat packed view of a contiguous parent whose generic per-dim step degenerated to 0.
        // KV get_k/get_v (non-transposed) hit this: ne[2]=n_kv while nb[3] still spans full kv_size,
        // so ggml_is_contiguous() is false but ggml_is_contiguously_allocated() is true.
        else if(std::any_of(step.begin(), step.end(), [](uint32_t s){ return s == 0; }) &&
                ggml_is_contiguous(src0) &&
                ggml_is_contiguously_allocated(tensor) &&
                (offset % ggml_type_size(src0->type)) == 0) {
            const auto pshape = parent->logical_shape();
            const uint32_t Cc = pshape[-1];
            const uint32_t off_e = (uint32_t)(offset / ggml_type_size(src0->type));
            const uint32_t len_e = (uint32_t)ggml_nelements(tensor);
            GGML_ASSERT(Cc != 0 && off_e % Cc == 0 && len_e % Cc == 0 &&
                "metalium: packed view not aligned to parent row width (unsupported)");
            const uint32_t r0 = off_e / Cc;
            const uint32_t nrows = len_e / Cc;
            const uint32_t r1 = r0 + nrows;
            if(pshape.rank() >= 2 && r1 <= (uint32_t)pshape[-2]) {
                std::array<uint32_t, GGML_MAX_DIMS> rstart{0, 0, r0, 0};
                std::array<uint32_t, GGML_MAX_DIMS> rend{pshape[0], pshape[1], r1, Cc};
                std::array<uint32_t, GGML_MAX_DIMS> rstep{1, 1, 1, 1};
                ttnn::Tensor tmp = ggml_metalium_narrow_single_dim_or_slice(*parent, rstart, rend, rstep);
                res = reshape_tt_tensor_into_ggml(tmp, tensor);
            } else {
                const uint32_t parent_volume = (uint32_t)ggml_nelements(src0);
                GGML_ASSERT(off_e + len_e <= parent_volume);
                ttnn::Tensor flat = ttnn::reshape(*parent, ttnn::Shape({1, 1, 1, parent_volume}));
                std::array<uint32_t, GGML_MAX_DIMS> fstart{0, 0, 0, off_e};
                std::array<uint32_t, GGML_MAX_DIMS> fend{1, 1, 1, off_e + len_e};
                std::array<uint32_t, GGML_MAX_DIMS> fstep{1, 1, 1, 1};
                ttnn::Tensor tmp = ggml_metalium_narrow_single_dim_or_slice(flat, fstart, fend, fstep);
                res = reshape_tt_tensor_into_ggml(tmp, tensor);
            }
        }
        // Strided / transposed views (e.g. v_trans V cache): never call TT slice with step=0.
        else if(std::any_of(step.begin(), step.end(), [](uint32_t s){ return s == 0; })) {
            GGML_ASSERT(src0->buffer != nullptr);
            std::vector<uint8_t> parent_host(ggml_nbytes(src0));
            ggml_backend_metalium_buffer_get_tensor(src0->buffer, src0, parent_host.data(), 0, parent_host.size());
            const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
            std::vector<uint8_t> view_host((size_t)ggml_nelements(tensor) * ggml_type_size(tensor->type) / ggml_blck_size(tensor->type));
            size_t o = 0;
            for(int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
                for(int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
                    for(int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                        const size_t src_off = offset
                            + (size_t)i1 * tensor->nb[1]
                            + (size_t)i2 * tensor->nb[2]
                            + (size_t)i3 * tensor->nb[3];
                        GGML_ASSERT(src_off + row_bytes <= parent_host.size());
                        GGML_ASSERT(o + row_bytes <= view_host.size());
                        memcpy(view_host.data() + o, parent_host.data() + src_off, row_bytes);
                        o += row_bytes;
                    }
                }
            }
            ggml_type ggtype = tensor->type;
            std::optional<tt::tt_metal::HostBuffer> storage;
            tt::tt_metal::DataType inter_ty = tt::tt_metal::DataType::BFLOAT16;
            if(ggtype == GGML_TYPE_F32) {
                storage = host_data_to_tt_host_buffer<float, bfloat16>((const float*)view_host.data(), view_host.size()/sizeof(float));
            } else if(ggtype == GGML_TYPE_F16) {
                storage = host_data_to_tt_host_buffer<ggml_fp16_t, bfloat16>((const ggml_fp16_t*)view_host.data(), view_host.size()/sizeof(ggml_fp16_t));
            } else if(ggtype == GGML_TYPE_BF16) {
                storage = host_data_to_tt_host_buffer<ggml_bf16_t, bfloat16>((const ggml_bf16_t*)view_host.data(), view_host.size()/sizeof(ggml_bf16_t));
            } else {
                GGML_ABORT("metalium: strided view fallback unsupported dtype");
            }
            ttsl::SmallVector<uint32_t> shape(GGML_MAX_DIMS, 1);
            for(int i = 0; i < GGML_MAX_DIMS; i++) {
                shape[i] = (uint32_t)tensor->ne[GGML_MAX_DIMS - i - 1];
            }
            ttnn::Tensor ht(std::move(*storage), ttnn::Shape(shape), inter_ty, tt::tt_metal::Layout::ROW_MAJOR);
            auto device = parent->device();
            tt::tt_metal::DataType final_ty = ggml2tt_type(ggtype, device->arch());
            res = ttnn::tilize_with_zero_padding(ht.to_device(device), std::nullopt, final_ty);
        }
        // The fast path, this is what TTNN is designed for (direct slicing)
        else {
            res = ggml_metalium_narrow_single_dim_or_slice(*parent, start, end, step);
        }"""

old_can = """static bool ggml_backend_metalium_can_set_rows(const struct ggml_tensor * dst)
{
    // Device KV SET_ROWS: not ready. Host ggml-layout round-trip writes are visible to
    // realize_ggml_view (verified) but greedy decode still diverges vs -nkvo ("isudiushed").
    // Keep implementation below for the next attempt; require -nkvo for quality.
    GGML_UNUSED(dst);
    return false;
}"""

new_can = """static bool ggml_backend_metalium_can_set_rows(const struct ggml_tensor * dst)
{
    // Device KV: require Metalium buffers on values + cache. Indices may be host (copied).
    if(dst == nullptr || dst->src[0] == nullptr || dst->src[2] == nullptr) {
        return false;
    }
    if(dst->src[0]->buffer == nullptr || dst->src[2]->buffer == nullptr) {
        return false;
    }
    auto is_metalium_buf = [](ggml_backend_buffer_t buf) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        return buft && buft->iface.get_name == ggml_backend_metalium_buffer_type_name;
    };
    if(!is_metalium_buf(dst->src[0]->buffer) || !is_metalium_buf(dst->src[2]->buffer)) {
        return false;
    }
    // Contiguous-rows SET_ROWS as used by llama KV (and 1-D special case).
    return ggml_is_contiguous_rows(dst->src[0]) && ggml_is_contiguous_rows(dst->src[2]);
}"""

if old_view not in text:
    sys.exit("old_view block not found")
if old_can not in text:
    sys.exit("old_can block not found")

text = text.replace(old_view, new_view, 1)
text = text.replace(old_can, new_can, 1)

needle = "static std::shared_ptr<ttnn::Tensor> realize_ggml_view_impl(const ggml_tensor* tensor);"
fwd = "static void ggml_backend_metalium_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor *tensor, void *data, size_t offset, size_t size);"
if needle not in text:
    sys.exit("realize forward decl not found")
# Only add if not already present before realize_ggml_view_impl
pre = text.split(needle, 1)[0]
if fwd not in pre:
    text = text.replace(needle, needle + "\n" + fwd, 1)

# ggml_backend_metalium_buffer_type_name is defined later in the file; add a forward decl.
name_fwd = "static const char * ggml_backend_metalium_buffer_type_name(ggml_backend_buffer_type_t buft);"
if name_fwd not in text:
    # place near other metalium buffer decls if possible, else before can_set_rows
    anchor = "static bool ggml_backend_metalium_can_set_rows(const struct ggml_tensor * dst)"
    if anchor not in text:
        sys.exit("can_set_rows anchor missing after replace")
    text = text.replace(anchor, name_fwd + "\n\n" + anchor, 1)

path.write_text(text)
print("patched", path)