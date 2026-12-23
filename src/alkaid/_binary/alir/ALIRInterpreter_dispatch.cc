#include "ALIRInterpreter.hh"
#include "alir_kernels.hh"

namespace alir {

    template <int B, typename T>
    void ALIRInterpreter::exec_batch_core(const T *inputs, size_t batch_size, int64_t *buffer) const {
        const auto slot = [buffer](uint32_t addr) { return buffer + (size_t)addr * B; };
        for (size_t i = 0; i < n_ops; ++i) {
            const Op &op = ops[i];
            int64_t *out = slot(op.h.addr_out);
            switch (op.h.opcode) {
            case -2: op_neg<B>(out, slot(op.neg.a0)); break;
            case -1:
                op_input<B>(
                    out, inputs, n_in, op.input, input_scales[i], inp_shifts[op.input.input_idx], batch_size
                );
                break;
            case 0:
            case 1: op_shift_add<B>(out, slot(op.add_sub.a0), slot(op.add_sub.a1), op.add_sub); break;
            case 2:
            case 3: op_quantize<B>(out, slot(op.reduce.a0), op.reduce); break;
            case 4: op_const_add<B>(out, slot(op.const_add.a0), op.const_add); break;
            case 5: op_const<B>(out, op.constant.const_val); break;
            case 6: {
                const auto &mux = op.mux;
                op_msb_mux<B>(out, slot(mux.a0), slot(mux.a1), slot(mux.cond), mux);
                break;
            }
            case 7: op_mul<B>(out, slot(op.mul.a0), slot(op.mul.a1)); break;
            case 8: {
                const auto &lookup = op.lookup;
                const int64_t sign = (op.h.flags & 1) ? sign_from(op.h.w_in) : 0;
                const auto &table = lookup_tables[lookup.table_idx];
                op_lookup<B>(
                    out,
                    slot(lookup.a0),
                    table.data(),
                    table.size(),
                    lookup.data_high - sign,
                    ignore_oob_lookup
                );
                break;
            }
            case 9:
                op_bit_unary<B>(
                    out, slot(op.bit_un.a0), op.bit_un.sub_op, mask_from(op.h.w_in), op.h.flags & 1
                );
                break;
            case 10: {
                const auto &bit = op.bit_bin;
                op_bit_binary<B>(out, slot(bit.a0), slot(bit.a1), bit.shl_a, bit.shl_b, bit.bit_op);
                break;
            }
            case 11: op_sum<B>(out, buffer, op.sum); break;
            default:
                throw std::runtime_error(
                    "exec_batch_core: unknown opcode " + std::to_string(op.h.opcode) + " at index " +
                    std::to_string(i)
                );
            }
        }
    }

    template <int B>
    void ALIRInterpreter::exec_batch(
        const double *inputs,
        double *outputs,
        size_t batch_size,
        int64_t *buffer
    ) const {
        exec_batch_core<B>(inputs, batch_size, buffer);

        const size_t nout = n_out;
        for (size_t j = 0; j < nout; ++j) {
            const int32_t os = out_idxs_slot[j];
            if (os < 0) {
                for (size_t s = 0; s < batch_size; ++s)
                    outputs[s * nout + j] = 0.0;
                continue;
            }
            const int64_t *in_slot = buffer + (size_t)os * B;
            const double scale = output_scales[j];
            const bool neg = out_negs[j] != 0;
            if (neg) {
                for (size_t s = 0; s < batch_size; ++s)
                    outputs[s * nout + j] = static_cast<double>(-in_slot[s]) * scale;
            }
            else {
                for (size_t s = 0; s < batch_size; ++s)
                    outputs[s * nout + j] = static_cast<double>(in_slot[s]) * scale;
            }
        }
    }

    template <int B>
    void ALIRInterpreter::exec_batch(
        const int64_t *inputs,
        int64_t *outputs,
        size_t batch_size,
        int64_t *buffer
    ) const {
        exec_batch_core<B>(inputs, batch_size, buffer);
        const size_t nout = n_out;
        for (size_t j = 0; j < nout; ++j) {
            const int32_t slot = out_idxs_slot[j];
            if (slot < 0) {
                for (size_t s = 0; s < batch_size; ++s)
                    outputs[s * nout + j] = 0;
                continue;
            }
            const int64_t *input = buffer + (size_t)slot * B;
            const bool neg = out_negs[j] != 0;
            for (size_t s = 0; s < batch_size; ++s) {
                outputs[s * nout + j] = neg ? -input[s] : input[s];
            }
        }
    }

    template <int B>
    void ALIRInterpreter::dump_batch(
        const double *inputs,
        double *dump_outputs,
        size_t batch_size,
        int64_t *buffer
    ) const {
        exec_batch_core<B>(inputs, batch_size, buffer);

        const size_t nops = n_ops;
        for (size_t i = 0; i < nops; ++i) {
            const int64_t *slot = buffer + (size_t)ops[i].h.addr_out * B;
            const double scale = op_dump_scales[i];
            for (size_t s = 0; s < batch_size; ++s) {
                dump_outputs[s * nops + i] = static_cast<double>(slot[s]) * scale;
            }
        }
    }

    // Explicit instantiations — B choices picked by bindings.cc via pick_auto_config.
    template void ALIRInterpreter::exec_batch<1>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<4>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<8>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<16>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<1>(const int64_t *, int64_t *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<4>(const int64_t *, int64_t *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<8>(const int64_t *, int64_t *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<16>(const int64_t *, int64_t *, size_t, int64_t *) const;
    template void ALIRInterpreter::exec_batch<64>(const int64_t *, int64_t *, size_t, int64_t *) const;
    template void ALIRInterpreter::dump_batch<1>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::dump_batch<4>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::dump_batch<8>(const double *, double *, size_t, int64_t *) const;
    template void ALIRInterpreter::dump_batch<16>(const double *, double *, size_t, int64_t *) const;

} // namespace alir
