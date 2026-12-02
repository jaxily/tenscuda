#!/usr/bin/env python3
from pathlib import Path
import sys

path = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/jake/src/llama-tt/ggml/src/ggml-metalium/ggml-metalium.cpp")
text = path.read_text()

old = r'''static void ggml_backend_metalium_set_rows(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, 2);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    ggml_tensor * cache = dst->src[2];
    ggml_tensor * src0 = dst->src[0];
    const ggml_tensor *idxs = dst->src[1];
    ggml_tensor_extra_metalium* real_dst_meta = (ggml_tensor_extra_metalium*)cache->extra;

    if(idxs->ne[0] == 1 && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1 && ggml_n_dims(cache) == 1) {
        auto src = realize_ggml_view(src0);
        if(src->dtype() != real_dst_meta->tensor->dtype()) {
            src = std::make_shared<ttnn::Tensor>(ttnn::typecast(*src, real_dst_meta->tensor->dtype()));
        }
        ggml_metalium_store_tensor(dst_meta, src);
        ggml_metalium_store_tensor(real_dst_meta, src);
        return;
    }

    const int64_t n_rows = src0->ne[1];
    const int64_t row_len = cache->ne[0];
    GGML_ASSERT(ggml_nelements(idxs) == n_rows);
    GGML_ASSERT(src0->ne[0] == row_len);

    // Indices from refreshed device copy or host
    std::vector<int64_t> rows((size_t)n_rows);
    const ggml_tensor * idxs_root = idxs;
    while(idxs_root->view_src) idxs_root = idxs_root->view_src;
    ggml_tensor_extra_metalium* idx_meta = (ggml_tensor_extra_metalium*)idxs_root->extra;
    if(idxs->buffer && ggml_backend_buffer_is_host(idxs->buffer) && idxs->data
        && (uintptr_t)idxs->data > 0x10000) {
        if(idxs->type == GGML_TYPE_I64) {
            memcpy(rows.data(), idxs->data, sizeof(int64_t) * (size_t)n_rows);
        } else {
            const int32_t * p = (const int32_t *)idxs->data;
            for(int64_t i = 0; i < n_rows; i++) rows[(size_t)i] = p[i];
        }
    } else {
        GGML_ASSERT(idx_meta && idx_meta->tensor);
        ttnn::Tensor idx_host = *idx_meta->tensor;
        if(idx_host.layout() == ttnn::TILE_LAYOUT) idx_host = ttnn::untilize(idx_host).cpu();
        else if(idx_host.storage_type() != ttnn::StorageType::HOST) idx_host = idx_host.cpu();
        auto idx_buf = idx_host.host_storage().buffer().get_shard({0, 0}).value();
        auto view = idx_buf.view_as<uint32_t>();
        for(int64_t i = 0; i < n_rows; i++) rows[(size_t)i] = view[(size_t)i];
    }

    // Use the same GGML-layout host round-trip as CPU SET_ROWS + sched copies.
    std::vector<uint8_t> src_host(ggml_nbytes(src0));
    std::vector<uint8_t> cache_host(ggml_nbytes(cache));
    ggml_backend_metalium_buffer_get_tensor(src0->buffer, src0, src_host.data(), 0, src_host.size());
    ggml_backend_metalium_buffer_get_tensor(cache->buffer, cache, cache_host.data(), 0, cache_host.size());

    const size_t row_nb = ggml_row_size(cache->type, row_len);
    const size_t src_row_nb = ggml_row_size(src0->type, row_len);
    GGML_ASSERT(row_nb == src_row_nb || cache->type != src0->type);

    static int s_log = 0;
    if(s_log < 6) {
        fprintf(stderr, "set_rows GGML-host n=%lld row0=%lld types %s<-%s\n",
            (long long)n_rows, (long long)rows[0], ggml_type_name(cache->type), ggml_type_name(src0->type));
        s_log++;
    }

    // Match ggml-cpu SET_ROWS: convert src rows into cache dtype if needed via float.
    std::vector<float> src_f32((size_t)row_len);
    std::vector<float> row_f32((size_t)row_len);
    for(int64_t i = 0; i < n_rows; i++) {
        const int64_t row = rows[(size_t)i];
        GGML_ASSERT(row >= 0 && row < cache->ne[1]);
        const void * src_row = src_host.data() + (size_t)i * ggml_row_size(src0->type, row_len);
        void * dst_row = cache_host.data() + (size_t)row * ggml_row_size(cache->type, row_len);
        if(src0->type == cache->type) {
            memcpy(dst_row, src_row, ggml_row_size(cache->type, row_len));
        } else {
            // src is F32 in llama SET_ROWS; cache often F16
            GGML_ASSERT(src0->type == GGML_TYPE_F32);
            if(cache->type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row((const float *)src_row, (ggml_fp16_t *)dst_row, row_len);
            } else if(cache->type == GGML_TYPE_BF16) {
                ggml_fp32_to_bf16_row((const float *)src_row, (ggml_bf16_t *)dst_row, row_len);
            } else if(cache->type == GGML_TYPE_F32) {
                memcpy(dst_row, src_row, sizeof(float) * (size_t)row_len);
            } else {
                GGML_ABORT("SET_ROWS: unsupported cache dtype");
            }
        }
    }

    ggml_backend_metalium_buffer_set_tensor(cache->buffer, cache, cache_host.data(), 0, cache_host.size());
    // Keep view handle in sync with root
    ggml_metalium_store_tensor(dst_meta, real_dst_meta->tensor);
    metalium_persist_inplace_view(dst, real_dst_meta->tensor);
}'''

new = r'''static void ggml_backend_metalium_set_rows(ggml_backend_metalium_context * ctx, struct ggml_tensor * dst)
{
    GGML_UNUSED(ctx);
    GGML_METALIUM_OP_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC0_SANITY_CHECK(dst);
    GGML_METALIUM_OP_SRC_SANITY_CHECK(dst, 2);

    ggml_tensor_extra_metalium* dst_meta = (ggml_tensor_extra_metalium*)dst->extra;
    ggml_tensor * cache = dst->src[2];
    ggml_tensor * src0 = dst->src[0];
    const ggml_tensor *idxs = dst->src[1];

    // SET_ROWS dst/cache may be a view/reshape of the real KV buffer (v_trans flattens V).
    // set_tensor() silently no-ops on view_src != NULL, so always read/write the root.
    ggml_tensor * root = cache;
    size_t view_offs = 0;
    while(root->view_src) {
        view_offs += root->view_offs;
        root = root->view_src;
    }
    ggml_tensor_extra_metalium* root_meta = (ggml_tensor_extra_metalium*)root->extra;
    GGML_ASSERT(root_meta && root_meta->tensor);

    if(idxs->ne[0] == 1 && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1 && ggml_n_dims(cache) == 1) {
        auto src = realize_ggml_view(src0);
        if(src->dtype() != root_meta->tensor->dtype()) {
            src = std::make_shared<ttnn::Tensor>(ttnn::typecast(*src, root_meta->tensor->dtype()));
        }
        ggml_metalium_store_tensor(dst_meta, src);
        ggml_metalium_store_tensor(root_meta, src);
        return;
    }

    // Match CPU SET_ROWS indexing (supports ne[2]/ne[3] head/batch dims + v_trans flat rows).
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne11 = idxs->ne[1];
    const int64_t ne12 = idxs->ne[2];
    GGML_ASSERT(cache->ne[0] == ne00);
    GGML_ASSERT(cache->ne[2] == ne02);
    GGML_ASSERT(cache->ne[3] == ne03);
    GGML_ASSERT(ne01 == idxs->ne[0]);

    // Pull indices (may be host or device)
    const int64_t n_idx = ggml_nelements(idxs);
    std::vector<int64_t> idx_host_vals((size_t)n_idx);
    {
        const ggml_tensor * idxs_root = idxs;
        while(idxs_root->view_src) idxs_root = idxs_root->view_src;
        ggml_tensor_extra_metalium* idx_meta = (ggml_tensor_extra_metalium*)idxs_root->extra;
        if(idxs->buffer && ggml_backend_buffer_is_host(idxs->buffer) && idxs->data
            && (uintptr_t)idxs->data > 0x10000) {
            if(idxs->type == GGML_TYPE_I64) {
                // may be a view; walk with nb
                for(int64_t i12 = 0; i12 < idxs->ne[2]; ++i12) {
                    for(int64_t i11 = 0; i11 < idxs->ne[1]; ++i11) {
                        for(int64_t i10 = 0; i10 < idxs->ne[0]; ++i10) {
                            const size_t o = (size_t)i10 + (size_t)i11*idxs->ne[0] + (size_t)i12*idxs->ne[0]*idxs->ne[1];
                            const char * p = (const char *)idxs->data + i10*idxs->nb[0] + i11*idxs->nb[1] + i12*idxs->nb[2];
                            idx_host_vals[o] = *(const int64_t *)p;
                        }
                    }
                }
            } else {
                for(int64_t i = 0; i < n_idx; i++) idx_host_vals[(size_t)i] = ((const int32_t *)idxs->data)[i];
            }
        } else {
            GGML_ASSERT(idx_meta && idx_meta->tensor);
            ttnn::Tensor t = *idx_meta->tensor;
            if(t.layout() == ttnn::TILE_LAYOUT) t = ttnn::untilize(t).cpu();
            else if(t.storage_type() != ttnn::StorageType::HOST) t = t.cpu();
            auto buf = t.host_storage().buffer().get_shard({0, 0}).value();
            auto view = buf.view_as<uint32_t>();
            GGML_ASSERT((int64_t)view.size() >= n_idx);
            for(int64_t i = 0; i < n_idx; i++) idx_host_vals[(size_t)i] = view[(size_t)i];
        }
    }

    std::vector<uint8_t> src_host(ggml_nbytes(src0));
    std::vector<uint8_t> root_host(ggml_nbytes(root));
    ggml_backend_metalium_buffer_get_tensor(src0->buffer, src0, src_host.data(), 0, src_host.size());
    ggml_backend_metalium_buffer_get_tensor(root->buffer, root, root_host.data(), 0, root_host.size());

    static int s_log = 0;
    if(s_log < 8) {
        fprintf(stderr, "set_rows root-write n_rows=%lld row0=%lld cache=%s root=%s view_offs=%zu types %s<-%s\n",
            (long long)ne01, (long long)idx_host_vals[0],
            cache->name, root->name, view_offs,
            ggml_type_name(cache->type), ggml_type_name(src0->type));
        s_log++;
    }

    auto idx_at = [&](int64_t i10, int64_t i11, int64_t i12) -> int64_t {
        const size_t o = (size_t)i10 + (size_t)i11*(size_t)idxs->ne[0] + (size_t)i12*(size_t)idxs->ne[0]*(size_t)idxs->ne[1];
        return idx_host_vals[o];
    };

    // CPU SET_ROWS: dst row at i1*nb1 + i02*nb2 + i03*nb3, with cache nb relative to its own base.
    // cache may be a view into root at view_offs.
    for(int64_t i03 = 0; i03 < ne03; ++i03) {
        for(int64_t i02 = 0; i02 < ne02; ++i02) {
            for(int64_t i01 = 0; i01 < ne01; ++i01) {
                const int64_t i12 = i03 % ne12;
                const int64_t i11 = i02 % ne11;
                const int64_t i1 = idx_at(i01, i11, i12);
                GGML_ASSERT(i1 >= 0 && i1 < cache->ne[1]);

                const char * src_row = (const char *)src_host.data()
                    + i01*src0->nb[1] + i02*src0->nb[2] + i03*src0->nb[3];
                // For host buffers nb is byte stride; src0 on device get_tensor returns contiguous pack.
                // Prefer contiguous packing from get_tensor output:
                src_row = (const char *)src_host.data()
                    + (size_t)(i01 + i02*ne01 + i03*ne01*ne02) * ggml_row_size(src0->type, ne00);

                char * dst_row = (char *)root_host.data() + view_offs
                    + (size_t)i1 * cache->nb[1]
                    + (size_t)i02 * cache->nb[2]
                    + (size_t)i03 * cache->nb[3];

                if(src0->type == cache->type) {
                    memcpy(dst_row, src_row, ggml_row_size(cache->type, ne00));
                } else {
                    GGML_ASSERT(src0->type == GGML_TYPE_F32);
                    if(cache->type == GGML_TYPE_F16) {
                        ggml_fp32_to_fp16_row((const float *)src_row, (ggml_fp16_t *)dst_row, ne00);
                    } else if(cache->type == GGML_TYPE_BF16) {
                        ggml_fp32_to_bf16_row((const float *)src_row, (ggml_bf16_t *)dst_row, ne00);
                    } else if(cache->type == GGML_TYPE_F32) {
                        memcpy(dst_row, src_row, sizeof(float) * (size_t)ne00);
                    } else {
                        GGML_ABORT("SET_ROWS: unsupported cache dtype");
                    }
                }
            }
        }
    }

    // Always upload the ROOT — never a view (set_tensor no-ops views).
    ggml_backend_metalium_buffer_set_tensor(root->buffer, root, root_host.data(), 0, root_host.size());
    ggml_metalium_store_tensor(dst_meta, root_meta->tensor);
    if(cache->extra) {
        ggml_metalium_store_tensor((ggml_tensor_extra_metalium*)cache->extra, root_meta->tensor);
    }
    metalium_persist_inplace_view(dst, root_meta->tensor);
}'''

if old not in text:
    sys.exit("old set_rows block not found")
path.write_text(text.replace(old, new, 1))
print("patched set_rows")