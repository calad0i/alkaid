#pragma once

#include "alir_types.hh"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace alir {
    namespace {

        template <int B> inline void op_neg(int64_t *out, const int64_t *in0) {
#pragma omp simd
            for (int s = 0; s < B; ++s)
                out[s] = -in0[s];
        }

        inline int64_t wrap(int64_t value, const OpHeader &h) {
            const uint64_t sign = (h.flags & 1) ? sign_from(h.w_out) : 0;
            return ((value & mask_from(h.w_out)) ^ sign) - sign;
        }

        inline int64_t rescale(int64_t value, int32_t shift) {
            return shift >= 0 ? value >> shift : value << -shift;
        }

        template <int B, typename T>
        inline void op_input(
            int64_t *out,
            const T *inputs,
            size_t n_in,
            const Op_Input &op,
            double scale,
            int32_t shift,
            size_t batch_size
        ) {
            for (size_t s = 0; s < batch_size; ++s) {
                const T v = inputs[s * n_in + op.input_idx];
                int64_t iv;
                if constexpr (std::is_same_v<T, int64_t>)
                    iv = rescale(v, -shift);
                else {
                    const double f = v * scale;
                    iv = static_cast<int64_t>(f);
                    iv -= static_cast<double>(iv) > f;
                }
                out[s] = wrap(iv, op.h);
            }
            for (size_t s = batch_size; s < B; ++s)
                out[s] = 0;
        }

        template <int B>
        inline void op_shift_add(int64_t *out, const int64_t *in0, const int64_t *in1, const Op_AddSub &op) {
#pragma omp simd
            for (int s = 0; s < B; ++s) {
                const int64_t a = in0[s] << op.shift0;
                const int64_t b = in1[s] << op.shift1;
                out[s] = rescale(op.h.opcode == 0 ? a + b : a - b, op.global_shift);
            }
        }

        template <int B> inline void op_sum(int64_t *out, const int64_t *buffer, const Op_Sum &op) {
            for (int s = 0; s < B; ++s) {
                int64_t acc = 0;
                for (uint32_t i = 0; i < op.n_terms; ++i) {
                    const auto &term = op.terms[i];
                    const int64_t v = buffer[(size_t)term.addr * B + s] << term.shift;
                    acc = term.sign > 0 ? acc + v : acc - v;
                }
                out[s] = rescale(acc, op.global_shift);
            }
        }

        template <int B> inline void op_quantize(int64_t *out, const int64_t *in0, const Op_ReluQuant &op) {
#pragma omp simd
            for (int s = 0; s < B; ++s) {
                const int64_t v = op.h.opcode == 2 && in0[s] < 0 ? 0 : in0[s];
                out[s] = wrap(rescale(v, op.reduce_shift), op.h);
            }
        }

        template <int B> inline void op_const_add(int64_t *out, const int64_t *in0, const Op_ConstAdd &op) {
#pragma omp simd
            for (int s = 0; s < B; ++s)
                out[s] = rescale((in0[s] << op.shift) + op.value, op.global_shift);
        }

        template <int B> inline void op_const(int64_t *out, int64_t constv) {
#pragma omp simd
            for (int s = 0; s < B; ++s)
                out[s] = constv;
        }

        template <int B>
        inline void op_msb_mux(
            int64_t *out,
            const int64_t *in0,
            const int64_t *in1,
            const int64_t *inc,
            const Op_MsbMux &op
        ) {
            for (int s = 0; s < B; ++s) {
                const bool cond = (inc[s] >> (op.h.w_in - 1)) & 1;
                out[s] = wrap(cond ? in0[s] << op.shift0 : in1[s] << op.shift1, op.h);
            }
        }

        template <int B> inline void op_mul(int64_t *out, const int64_t *in0, const int64_t *in1) {
#pragma omp simd
            for (int s = 0; s < B; ++s)
                out[s] = in0[s] * in1[s];
        }

        template <int B>
        inline void op_lookup(
            int64_t *out,
            const int64_t *in0,
            const int32_t *table,
            int64_t table_size,
            int64_t off,
            bool allow_oob_lookup
        ) {
            for (int s = 0; s < B; ++s) {
                int64_t index = in0[s] - off;
                if (index < 0 || index >= table_size) {
                    if (allow_oob_lookup) {
                        static thread_local uint32_t lcg = 0x114514u;
                        lcg = lcg * 1664525u + 1013904223u;
                        out[s] = static_cast<int64_t>(static_cast<int32_t>(lcg));
                        continue;
                    }
                    throw std::runtime_error(
                        "Logic lookup index out of bounds: " + std::to_string(index) +
                        " vs table_size=" + std::to_string(table_size)
                    );
                }
                out[s] = static_cast<int64_t>(table[index]);
            }
        }

        template <int B>
        inline void
        op_bit_unary(int64_t *out, const int64_t *in0, int32_t sub_op, int64_t mask_in, bool out_signed) {
            switch (sub_op) {
            case 0: // NOT
                if (out_signed) {
#pragma omp simd
                    for (int s = 0; s < B; ++s)
                        out[s] = ~in0[s];
                }
                else {
#pragma omp simd
                    for (int s = 0; s < B; ++s)
                        out[s] = (~in0[s]) & mask_in;
                }
                break;
            case 1: // REDUCE_OR
#pragma omp simd
                for (int s = 0; s < B; ++s)
                    out[s] = (in0[s] != 0);
                break;
            case 2: // REDUCE_AND
#pragma omp simd
                for (int s = 0; s < B; ++s)
                    out[s] = ((in0[s] & mask_in) == mask_in);
                break;
            default: throw std::runtime_error("Unknown bit unary sub_op=" + std::to_string(sub_op));
            }
        }

        template <int B>
        inline void op_bit_binary(
            int64_t *out,
            const int64_t *in0,
            const int64_t *in1,
            int32_t sh_left_0,
            int32_t sh_left_1,
            int32_t bit_op
        ) {
            switch (bit_op) {
            case 0:
#pragma omp simd
                for (int s = 0; s < B; ++s)
                    out[s] = (in0[s] << sh_left_0) & (in1[s] << sh_left_1);
                break;
            case 1:
#pragma omp simd
                for (int s = 0; s < B; ++s)
                    out[s] = (in0[s] << sh_left_0) | (in1[s] << sh_left_1);
                break;
            case 2:
#pragma omp simd
                for (int s = 0; s < B; ++s)
                    out[s] = (in0[s] << sh_left_0) ^ (in1[s] << sh_left_1);
                break;
            default: throw std::runtime_error("Unknown bit binary bit_op=" + std::to_string(bit_op));
            }
        }

    } // anonymous namespace
} // namespace alir
