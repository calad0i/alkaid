import ctypes
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from ...stateful import FSM, Signal
from ...stateful.passes import fuse_fsm_ternary, hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident
from ...trace.passes import add_surrogate, dead_code_elimin, fuse_ternary_adders
from ...trace.pipeline import to_pipeline
from ...types import CombLogic, Precision
from ._utils import _all_combs, _apply_default_no_shreg, canon_name, run_make_build, verilator_warn_suppression

P_I64 = ctypes.POINTER(ctypes.c_int64)
P_F64 = ctypes.POINTER(ctypes.c_double)
PP_F64 = ctypes.POINTER(P_F64)
P_SIZE = ctypes.POINTER(ctypes.c_size_t)


def _max_init_width(fsm: FSM) -> int:
    width = max((sig.width for sig in fsm.signals.values() if sig.rst_to is not None), default=0)
    for sub in fsm.submodules.values():
        width = max(width, _max_init_width(sub))
    return width


def _verilator_ident(name: str) -> str:
    return name.replace('__', '___05F')


def _padded_precision(sig: Signal) -> Precision:
    nz = [p for p in sig.precisions if sum(p) > 0]
    if not nz:
        return Precision(False, 0, 1)
    kif = np.max(nz, axis=0)
    return Precision(bool(kif[0]), int(kif[1]), int(kif[2]))


def _normalize_dtype(dtype: Any | None, arr: np.ndarray | None = None) -> np.dtype:
    if dtype is None:
        if arr is not None and arr.dtype == np.dtype(np.int64):
            return np.dtype(np.int64)
        return np.dtype(np.float64)
    dt = np.dtype(dtype)
    assert dt in (np.dtype(np.float64), np.dtype(np.int64)), f'Unsupported dtype {dt}; expected np.float64 or np.int64'
    return dt


def _as_1d_values(sig: Signal, values: Any, dtype: np.dtype) -> np.ndarray:
    arr = np.asarray(values, dtype=dtype).reshape(-1)
    assert arr.size == sig.size, f'Signal {sig.name} expects {sig.size} values, got {arr.size}'
    return np.ascontiguousarray(arr)


def _as_port_matrix(sig: Signal, values: np.ndarray) -> NDArray[np.float64]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1 and sig.size == 1:
        values = values.reshape(-1, 1)
    else:
        values = values.reshape(values.shape[0], sig.size)
    return np.ascontiguousarray(values, dtype=np.float64)


def _ptr(arr: np.ndarray, pointer_t):
    return arr.ctypes.data_as(pointer_t)


def _validate_period0_comb_only(fsm: FSM):
    has_period0_schedule = any(sig.schedule is not None and sig.schedule.period == 0 for sig in fsm.inp_signals + fsm.out_signals)
    if has_period0_schedule and fsm.has_clocked_regs:
        raise ValueError('period-0 schedules are only valid for combinational FSMs with no registers')


def _is_output_registered(fsm: FSM) -> bool:
    live = [s for s in fsm.out_signals if s.width > 0]
    if not live:
        return False
    clocked = fsm.clocked_regs
    for s in live:
        if s.name in clocked:
            continue
        writes = fsm.writes_into(s)
        views = sorted(c.dst.view for c in writes)
        if any(a[1] > b[0] for a, b in zip(views, views[1:])) or sum(c.dst.width for c in writes) != s.width:
            return False
        if any(
            c.enable_if is not None
            or c.alt_src is not None
            or c.dst._dynamic_bias is not None
            or c.src._dynamic_bias is not None
            or c.src.name not in clocked
            for c in writes
        ):
            return False
    return True


def _write_ooc_scripts(
    src_root: Path,
    out_dir: Path,
    prj_name: str,
    flavor: str,
    part_name: str,
):
    for path in src_root.glob('common_source/build_*_prj.tcl'):
        with open(path) as f:
            tcl = f.read()
        tcl = tcl.replace('$::env(DEVICE)', part_name)
        tcl = tcl.replace('$::env(PROJECT_NAME)', prj_name)
        tcl = tcl.replace('$::env(SOURCE_TYPE)', flavor)
        with open(out_dir / path.name, 'w') as f:
            f.write(tcl)


def _io_delay_constraint_lines(kind: str, signals: Sequence[Signal]) -> str:
    assert kind in ('input', 'output')
    lines = []
    for sig in signals:
        port = f'{{{sig.name}[*]}}'
        lines.append(f'set_{kind}_delay -clock sys_clk -max $delay_max [get_ports {port}]')
        lines.append(f'set_{kind}_delay -clock sys_clk -min $delay_min [get_ports {port}]')
    return '\n'.join(lines)


def _io_delay_constraints(fsm: FSM) -> str:
    sections = []
    inp_sigs = [s for s in fsm.inp_signals if s.width]
    out_sigs = [s for s in fsm.out_signals if s.width]
    if inp_sigs:
        sections.append(f'# Input constraints\n{_io_delay_constraint_lines("input", inp_sigs)}')
    if out_sigs:
        sections.append(f'# Output constraints\n{_io_delay_constraint_lines("output", out_sigs)}')
    return '\n\n'.join(sections)


def _write_constraints(
    src_root: Path,
    out_dir: Path,
    prj_name: str,
    fsm: FSM,
    clock_period: float,
    clock_uncertainty: float,
    io_delay_minmax: tuple[float, float],
):
    for fmt in ('xdc', 'sdc'):
        with open(src_root / f'common_source/template.{fmt}') as f:
            constraint = f.read()
        constraint = constraint.replace('$::env(CLOCK_PERIOD)', str(clock_period))
        constraint = constraint.replace('$::env(UNCERTAINITY_SETUP)', str(clock_uncertainty))
        constraint = constraint.replace('$::env(UNCERTAINITY_HOLD)', str(clock_uncertainty))
        constraint = constraint.replace('$::env(DELAY_MAX)', str(io_delay_minmax[1]))
        constraint = constraint.replace('$::env(DELAY_MIN)', str(io_delay_minmax[0]))
        constraint = constraint.replace('$::env(IO_DELAY_CONSTRAINTS)', _io_delay_constraints(fsm))
        with open(out_dir / f'src/{prj_name}.{fmt}', 'w') as f:
            f.write(constraint)


def verilog_comb_logic_gen_xls(sol: CombLogic, fn_name: str, print_latency: bool = False, timescale: str | None = None):
    del print_latency
    from ..xls.xls_codegen import build_xls_function

    pkg, _fn = build_xls_function(sol, fn_name)
    result = pkg.schedule_and_codegen(generator='combinational', output_port_name='model_out')
    verilog = result.get_verilog_text()
    if timescale is not None:
        verilog = f'{timescale}\n\n' + verilog
    return verilog


def _collect_reset_chains(cur: FSM) -> list[tuple[Signal, int]]:
    inp_names = {port.name for port in cur.inp_signals}
    sigs = cur.signals
    sub_chains = {k: _collect_reset_chains(sub) for k, sub in cur.submodules.items()}
    chains: list[tuple[Signal, int]] = [
        (sigs[pm[sr.name]][sr.view[0] : sr.view[1]], sc) for k, pm in cur.sub_insts for sr, sc in sub_chains[k]
    ]
    for sig in sigs.values():
        if sig.rst_if is not None:
            assert sig.rst_if.size == 1 and sig.rst_if.width == 1, f'Reset control {sig.rst_if.name} must be a single bit'
            chains.append((sig.rst_if, 1))
    resolved: list[tuple[Signal, int]] = []
    for rst, cycles in chains:
        seen: set[tuple[str, tuple[int, int]]] = set()
        while rst.name not in inp_names:
            key = (rst.name, rst.view)
            assert key not in seen, f'Cycle in reset-control chain at {rst.name}'
            seen.add(key)
            lane = rst.view[0]
            drivers = [
                c
                for c in cur.writes_into(rst)
                if c.dst.view == rst.view or (c.dst._dynamic_bias is None and lane in range(*c.dst.view))
            ]
            assert len(drivers) == 1, f'Internal reset control {rst.name} must have one direct driver'
            driver = drivers[0]
            assert driver.enable_if is None and driver.alt_src is None, (
                f'Internal reset control {rst.name} must have an unconditional driver'
            )
            rst = driver.src[lane - driver.dst.view[0]]
            assert rst.size == 1 and rst.width == 1, f'Reset control {rst.name} must be a single bit'
            cycles += int(driver.clocked)
        resolved.append((rst, cycles))
    return resolved


def fsm_config_gen(fsm: FSM, module_name: str) -> str:
    signals = fsm.inp_signals + fsm.out_signals
    n_inputs = len(fsm.inp_signals)
    n_outputs = len(fsm.out_signals)
    sizes_str = ', '.join(str(sig.size) for sig in signals)
    top_module = f'{module_name}_wrapper'
    name_to_id = {sig.name: i for i, sig in enumerate(signals)}

    reset_ids: list[int] = []
    seen_resets: set[str] = set()
    reset_assert_cycles = 0
    for rst, assert_cycles in _collect_reset_chains(fsm):
        reset_assert_cycles = max(reset_assert_cycles, assert_cycles)
        if rst.name not in seen_resets:
            seen_resets.add(rst.name)
            reset_ids.append(name_to_id[rst.name])

    visit_cases = []
    for signal_id, sig in enumerate(signals):
        pp = _padded_precision(sig)
        bw = sum(pp)
        assert bw <= 64, f'Signal {sig.name} has a {bw}-bit element; int64 get/set supports at most 64 bits per element'
        member = f'dut->{_verilator_ident(sig.name)}'
        visit_cases.append(
            f'        case {signal_id}:\n'
            f'            fn({member}, '
            f'std::integral_constant<size_t, {sig.size}>{{}}, '
            f'std::integral_constant<size_t, {bw}>{{}}, '
            f'std::integral_constant<bool, {str(bool(pp.signed)).lower()}>{{}}, '
            f'std::integral_constant<int, {pp.fractional}>{{}});\n'
            f'            return;'
        )
    visit_cases_str = '\n'.join(visit_cases)

    reset_ids_decl = ''
    if reset_ids:
        reset_ids_decl = f'\n    static constexpr size_t reset_signal_ids[] = {{{", ".join(str(r) for r in reset_ids)}}};'

    sched_decls: list[str] = []
    sched_entries: list[str] = []
    for signal_id, sig in enumerate(signals):
        if sig.schedule is None:
            sched_entries.append('        {0, 1, 0, nullptr}')
            continue
        mask = ', '.join('1' if b else '0' for b in sig.schedule.valid_mask)
        sched_decls.append(f'    static constexpr uint8_t sched_mask_{signal_id}[] = {{{mask}}};')
        sched_entries.append(f'        {{1, {sig.schedule.period}, {sig.schedule.bias}, sched_mask_{signal_id}}}')
    sched_decls_str = ('\n'.join(sched_decls) + '\n') if sched_decls else ''
    sched_entries_str = ',\n'.join(sched_entries)

    return f"""#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "V{top_module}.h"
#include "fsm_wrapper.hh"

namespace {{
struct fsm_config {{
    using dut_t = V{top_module};

    static constexpr size_t n_inputs = {n_inputs};
    static constexpr size_t n_outputs = {n_outputs};
    static constexpr size_t signal_sizes[] = {{{sizes_str}}};

    static constexpr size_t n_reset_signals = {len(reset_ids)};{reset_ids_decl}
    static constexpr size_t reset_assert_cycles = {reset_assert_cycles};

{sched_decls_str}    static constexpr fsm_schedule_config_t signal_schedules[] = {{
{sched_entries_str}
    }};

    template <typename Fn> static void visit_signal(dut_t *dut, size_t signal_id, Fn &&fn) {{
        switch (signal_id) {{
{visit_cases_str}
        default:
            assert(false && "Unknown FSM signal id");
        }}
    }}
}};

using fsm_config_t = fsm_config;
}}  // namespace
"""


class RTLModel:
    def __init__(
        self,
        logic: CombLogic | FSM,
        path: str | Path,
        prj_name: str | None = None,
        flavor: str = 'verilog',
        n_stages: int = -1,
        latency_cutoff: float = -1,
        print_latency: bool = True,
        part_name: str = 'xcvu13p-flga2577-2-e',
        clock_period: float = 5,
        clock_uncertainty: float = 0.1,
        io_delay_minmax: tuple[float, float] = (0.2, 0.4),
        ternary_fuse: bool = True,
        soft_hierarchy_hint: bool = False,
    ):
        self._flavor = flavor.lower()
        assert self._flavor in ('vhdl', 'verilog'), f'Unsupported flavor {flavor}, only vhdl and verilog are supported.'

        self._path = Path(path).resolve()
        raw_name = prj_name or (logic.name if isinstance(logic, FSM) else canon_name(self._path.stem))
        self._prj_name = sanitize_hdl_ident(
            raw_name,
            flavor=self._flavor,
            reserved=hdl_unit_reserved(self._flavor),
        )
        self._print_latency = print_latency
        self.__src_root = Path(__file__).parent
        self._part_name = part_name
        self._soft_hierarchy_hint = soft_hierarchy_hint
        self._clock_period = clock_period
        self._clock_uncertainty = clock_uncertainty
        self._io_delay_minmax = io_delay_minmax
        self._comb: CombLogic | None = None
        self._dirty = False

        if isinstance(logic, CombLogic):
            autopipeline = n_stages > 0 or latency_cutoff > 0
            if ternary_fuse:
                comb = add_surrogate(dead_code_elimin(fuse_ternary_adders(logic)), _skip_op8_cost=True)
            else:
                comb = logic
            self._comb = comb
            if autopipeline:
                self.fsm = to_pipeline(
                    comb,
                    n_stages=n_stages if n_stages > 0 else None,
                    latency_cutoff=latency_cutoff if latency_cutoff > 0 else None,
                    verbose=False,
                )
            else:
                self.fsm = to_pipeline(comb, n_stages=1, reg_inp=False, reg_out=False, verbose=False)
        else:
            self.fsm = fuse_fsm_ternary(logic) if ternary_fuse else logic

        _validate_period0_comb_only(self.fsm)
        self._signals = self.fsm.inp_signals + self.fsm.out_signals
        self._signal_ids = {sig.name: i for i, sig in enumerate(self._signals)}
        self._uuid: str | None = None

    @property
    def reg_bits(self) -> int:
        return self.fsm.reg_bits

    @property
    def scheduled(self) -> bool:
        return self.fsm.scheduled

    @property
    def latency(self) -> int | None:
        return self.fsm.latency

    @property
    def II(self) -> int | None:
        return self.fsm.II

    def write(
        self,
        metadata: None | dict[str, Any] = None,
        xls_opt: bool = False,
        default_no_shreg: bool = True,
    ):
        (self._path / 'src/static').mkdir(parents=True, exist_ok=True)
        (self._path / 'sim').mkdir(parents=True, exist_ok=True)
        (self._path / 'model').mkdir(parents=True, exist_ok=True)

        flavor = self._flavor
        suffix = 'v' if flavor == 'verilog' else 'vhd'
        comb_logic_gen_fn = None
        fsm = sanitize_hdl_fsm(self.fsm, flavor=flavor, top_name=self._prj_name)
        if default_no_shreg:
            fsm = _apply_default_no_shreg(fsm)
        if flavor == 'vhdl':
            assert not xls_opt, 'XLS optimizations are not supported for VHDL codegen.'
            from .vhdl.fsm import fsm_logic_gen, generate_io_wrapper
        else:
            from .verilog.fsm import fsm_logic_gen, generate_io_wrapper

            if xls_opt:
                comb_logic_gen_fn = verilog_comb_logic_gen_xls

        codes = fsm_logic_gen(
            fsm,
            self._prj_name,
            print_latency=self._print_latency,
            timescale='`timescale 1 ns / 1 ps',
            comb_logic_gen_fn=comb_logic_gen_fn,
        )
        codes[f'{self._prj_name}_wrapper'] = generate_io_wrapper(fsm, self._prj_name)
        for name, code in codes.items():
            with open(self._path / f'src/{name}.{suffix}', 'w') as f:
                f.write(code)

        for path in self.__src_root.glob(f'{flavor}/source/*.{suffix}'):
            shutil.copy(path, self._path / 'src/static')

        hint = self.__src_root / 'common_source/soft_hierarchy.xdc'
        (self._path / 'src/static/soft_hierarchy.xdc').write_text(hint.read_text() if self._soft_hierarchy_hint else '')

        _write_ooc_scripts(self.__src_root, self._path, self._prj_name, flavor, self._part_name)
        registered = self.fsm.has_clocked_regs
        if registered:
            _write_constraints(
                self.__src_root,
                self._path,
                self._prj_name,
                fsm,
                self._clock_period,
                self._clock_uncertainty,
                self._io_delay_minmax,
            )

        with open(self._path / 'sim/fsm_config.hh', 'w') as f:
            f.write(fsm_config_gen(fsm, self._prj_name))

        shutil.copy(self.__src_root / 'common_source/build_fsm_binder.mk', self._path / 'sim')
        shutil.copy(self.__src_root / 'common_source/fsm_wrapper.hh', self._path / 'sim')
        shutil.copy(self.__src_root / 'common_source/fsm_binder.cc', self._path / 'sim')
        shutil.copy(self.__src_root / 'common_source/ioutil.hh', self._path / 'sim')

        self.fsm.save(self._path / 'model/fsm.json.gz')
        if self._comb is not None:
            self._comb.save(self._path / 'model/comb.json.gz')

        _metadata: dict[str, Any] = {
            'flavor': self._flavor,
            'top_module': self._prj_name,
            'part_name': self._part_name,
            'signal_count': len(self._signals),
        }
        if self._comb is not None:
            _metadata.update(
                {
                    'cost': self._comb.cost,
                    'adder_size': self._comb.adder_size,
                    'carry_size': self._comb.carry_size,
                }
            )
        if registered:
            _metadata.update(
                {
                    'reg_bits': self.reg_bits,
                    'latency': self.latency,
                    'clock_period': self._clock_period,
                    'max_comb_delay': max((comb.latency[1] for comb in _all_combs(self.fsm)), default=0.0),
                    'clock_uncertainty': self._clock_uncertainty,
                    'io_delay_min': self._io_delay_minmax[0],
                    'io_delay_max': self._io_delay_minmax[1],
                }
            )
            if _is_output_registered(self.fsm):
                _metadata['output_registered'] = True
        if metadata is not None:
            _metadata.update({k: v for k, v in metadata.items() if k not in _metadata})
        with open(self._path / 'metadata.json', 'w') as f:
            json.dump(_metadata, f)
        self._dirty = flavor != 'verilog' or xls_opt

    def _compile(
        self,
        verbose=False,
        openmp: bool = True,
        nproc: int | None = None,
        o3: bool = False,
        clean: bool = True,
        _env: dict[str, str] | None = None,
    ):
        self._uuid = str(uuid4())
        env = os.environ.copy()
        env['VM_PREFIX'] = self._prj_name
        env['TOP_MODULE'] = f'{self._prj_name}_wrapper'
        env['SOURCE_TYPE'] = self._flavor
        env['STAMP'] = self._uuid
        env['EXTRA_CXXFLAGS'] = '-fopenmp' if openmp else ''
        env['VERILATOR_FLAGS'] = verilator_warn_suppression()
        if self._flavor == 'vhdl':
            # GHDL may fold the entire memory into one literal
            width = _max_init_width(self.fsm)
            if width > 65536:
                env['VERILATOR_FLAGS'] += f' --max-num-width {width}'
        if not self._dirty:
            env['VERILATOR_FLAGS'] = '-Wall ' + env['VERILATOR_FLAGS']
        if _env is not None:
            env.update(_env)
        if nproc is not None:
            env['N_JOBS'] = str(nproc)

        stale = (
            re.compile(
                rf'^lib{re.escape(self._prj_name)}_fsm_[0-9a-f]{{8}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{12}}\.so$'
            )
            if clean
            else None
        )
        run_make_build(self._path / 'sim', 'build_fsm_binder.mk', env, fast=o3, clean=clean, verbose=verbose, stale_lib_re=stale)
        self._load_lib(self._uuid)

    def compile(
        self,
        verbose=False,
        openmp: bool = True,
        nproc: int | None = None,
        o3: bool = False,
        clean: bool = True,
        metadata: None | dict[str, Any] = None,
        xls_opt: bool = False,
        default_no_shreg: bool = True,
        _env: dict[str, str] | None = None,
    ):
        self.write(metadata=metadata, xls_opt=xls_opt, default_no_shreg=default_no_shreg)
        self._compile(verbose=verbose, openmp=openmp, nproc=nproc, o3=o3, clean=clean, _env=_env)

    def _destroy(self):
        if not self._is_loaded():
            return
        self._lib.fsm_destroy(self._handle)
        del self._handle
        del self._lib
        self._uuid = None

    def _configure_lib(self):
        assert self._lib is not None
        specs = {
            'fsm_create': (ctypes.c_void_p, []),
            'fsm_destroy': (None, [ctypes.c_void_p]),
            'fsm_soft_reset': (None, [ctypes.c_void_p]),
            'fsm_eval': (None, [ctypes.c_void_p]),
            'fsm_tick': (None, [ctypes.c_void_p]),
            'fsm_time': (ctypes.c_size_t, [ctypes.c_void_p]),
            'fsm_set_signal': (None, [ctypes.c_void_p, ctypes.c_size_t, P_I64]),
            'fsm_get_signal': (None, [ctypes.c_void_p, ctypes.c_size_t, P_I64]),
            'fsm_set_signal_f64': (None, [ctypes.c_void_p, ctypes.c_size_t, P_F64]),
            'fsm_get_signal_f64': (None, [ctypes.c_void_p, ctypes.c_size_t, P_F64]),
            'fsm_run': (
                None,
                [ctypes.c_void_p, PP_F64, P_SIZE, PP_F64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_size_t],
            ),
            'openmp_enabled': (ctypes.c_bool, []),
        }
        for name, (restype, argtypes) in specs.items():
            fn = getattr(self._lib, name)
            fn.restype = restype
            fn.argtypes = argtypes

    def _load_lib(self, uuid: str | None = None):
        uuid = uuid if uuid is not None else self._uuid
        if uuid is None:
            libs = list((self._path / 'sim').glob(f'lib{self._prj_name}_fsm_*.so'))
            if len(libs) != 1:
                raise RuntimeError(f'Cannot load FSM library, found {len(libs)} libraries in {self._path / "sim"}')
            uuid = libs[0].name.removeprefix(f'lib{self._prj_name}_fsm_').removesuffix('.so')
        self._uuid = uuid
        lib_path = self._path / f'sim/lib{self._prj_name}_fsm_{uuid}.so'
        if not lib_path.exists():
            raise RuntimeError(f'Library {lib_path} does not exist')

        self._destroy()
        self._lib = ctypes.CDLL(str(lib_path))
        self._configure_lib()
        self._handle = ctypes.c_void_p(self._lib.fsm_create())

    def _is_loaded(self):
        return hasattr(self, '_lib') and hasattr(self, '_handle')

    def _assert_loaded(self):
        assert self._is_loaded(), 'FSM library is not loaded; call compile() first'

    @property
    def t(self) -> int:
        self._assert_loaded()
        return int(self._lib.fsm_time(self._handle))

    def _signal(self, name: str) -> tuple[int, Signal]:
        signal_id = self._signal_ids[name]
        return signal_id, self._signals[signal_id]

    def eval(self):
        self._assert_loaded()
        self._lib.fsm_eval(self._handle)

    def tick(self):
        self._assert_loaded()
        self._lib.fsm_tick(self._handle)

    def soft_reset(self):
        self._assert_loaded()
        self._lib.fsm_soft_reset(self._handle)

    def set_port(self, name: str, values: Any, dtype: Any | None = None):
        self._assert_loaded()
        signal_id, sig = self._signal(name)
        dtype = _normalize_dtype(dtype, np.asarray(values))
        arr = _as_1d_values(sig, values, dtype)
        if dtype == np.dtype(np.float64):
            self._lib.fsm_set_signal_f64(self._handle, signal_id, _ptr(arr, P_F64))
        else:
            raw = np.ascontiguousarray(arr.astype(np.int64, copy=False))
            self._lib.fsm_set_signal(self._handle, signal_id, _ptr(raw, P_I64))

    def get_port(self, name: str, dtype: Any = np.float64, scalar: bool = False):
        self._assert_loaded()
        signal_id, sig = self._signal(name)
        dtype = _normalize_dtype(dtype)
        if dtype == np.dtype(np.float64):
            out = np.empty(sig.size, dtype=np.float64)
            self._lib.fsm_get_signal_f64(self._handle, signal_id, _ptr(out, P_F64))
        else:
            out = np.empty(sig.size, dtype=np.int64)
            self._lib.fsm_get_signal(self._handle, signal_id, _ptr(out, P_I64))
        if scalar:
            assert sig.size == 1, f'Signal {sig.name} has size {sig.size}; scalar=True is only accepted for size-1 signals'
            return out[0].item()
        return out

    def canonicalize_inp_data(
        self, data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray
    ) -> dict[str, np.ndarray]:
        datamap: dict[str, np.ndarray]
        fed = self.fsm.fed_signals
        if isinstance(data, np.ndarray):
            ports = fed or self.fsm.inp_signals
            assert len(ports) == 1, 'Data array provided for multiple input signals'
            datamap = {ports[0].name: data}
        elif isinstance(data, Sequence) and not isinstance(data, Mapping):
            assert len(data) > 0, 'Data sequence cannot be empty'
            _data = data[0]
            if isinstance(_data, Mapping):
                datamap = {k: np.concatenate([d[k] for d in data]) for k in _data.keys()}
            else:
                assert isinstance(_data, np.ndarray)
                assert len(fed) <= len(data) <= len(self.fsm.inp_signals)
                ports = (
                    self.fsm.inp_signals
                    if len(data) == len(self.fsm.inp_signals)
                    else (fed + self.fsm.reset_signals)[: len(data)]
                )
                datamap = {port.name: data[i] for i, port in enumerate(ports)}  # type: ignore[index]
        else:
            assert isinstance(data, Mapping)
            datamap = {k: np.asarray(v) for k, v in data.items()}
        return {k: np.asarray(v, dtype=np.float64) for k, v in datamap.items()}

    def run(
        self,
        data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray,
        steps: int | None = None,
        scheduled: bool | None = None,
        output_only: bool = True,
        extra_steps: int = 0,
        n_threads: int = 1,
    ) -> dict[str, np.ndarray]:
        self._assert_loaded()
        assert output_only, 'Internal tracing is not supported; expose debug signals as output ports'

        t0 = self.t
        fed = self.fsm.fed_signals
        raw_data = self.canonicalize_inp_data(data)

        for port in fed:
            assert port.name in raw_data, f'Missing input port {port.name} in data'

        is_scheduled = self.fsm.scheduled
        if scheduled is None:
            scheduled = is_scheduled
        if not is_scheduled and scheduled:
            raise ValueError('Cannot run in scheduled mode when not all signals have schedules')

        if scheduled:
            present_ports = tuple(p for p in self.fsm.inp_signals if p.name in raw_data and p.schedule is not None)
        else:
            present_ports = tuple(p for p in self.fsm.inp_signals if p.name in raw_data)
        formatted = {
            port.name: _as_port_matrix(port, raw_data[port.name]) for port in self.fsm.inp_signals if port.name in raw_data
        }

        if steps is None:
            if not present_ports:
                steps = 0
            elif scheduled:
                steps = min(
                    port.schedule.dense_idx_to_t(port.schedule.t_to_dense_idx(t0 - 1) + n) + 1 - t0  # type: ignore[union-attr]
                    if (n := len(formatted[port.name]))
                    else 0
                    for port in present_ports
                )
            else:
                steps = min(len(formatted[port.name]) for port in present_ports)

        total_steps = steps + extra_steps

        input_data = (P_F64 * len(self.fsm.inp_signals))()
        input_n_samples = (ctypes.c_size_t * len(self.fsm.inp_signals))()
        for i, port in enumerate(self.fsm.inp_signals):
            if port.name in formatted:
                samples = formatted[port.name]
                input_data[i] = _ptr(samples, P_F64)
                input_n_samples[i] = samples.shape[0]

        results = dict[str, NDArray[np.float64]]()
        output_data = (P_F64 * len(self.fsm.out_signals))()
        for j, port in enumerate(self.fsm.out_signals):
            if scheduled:
                n_outputs = port.schedule.n_valid_samples_between(t0, t0 + total_steps)  # type: ignore[union-attr]
            else:
                n_outputs = total_steps
            out = np.empty((n_outputs, port.size), dtype=np.float64)
            results[port.name] = out
            output_data[j] = _ptr(out, P_F64)

        if n_threads < 0:
            n_threads = 1
        self._lib.fsm_run(self._handle, input_data, input_n_samples, output_data, steps, extra_steps, int(scheduled), n_threads)

        return results

    def predict(
        self,
        data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray,
        n_threads: int = 0,
        always_return_dict: bool = False,
    ) -> dict[str, np.ndarray] | np.ndarray:
        """Evaluate scheduled frames. Each period denotes an independent frame without cross-frame state dependencies."""
        _period = set()
        for port in self.fsm.fed_signals + self.fsm.out_signals:
            assert port.schedule is not None, f'Port {port.name} does not have a schedule'
            _period.add(port.schedule.period)
        assert len(_period) == 1, 'All signals must have the same schedule period'
        extra_steps: int = max((port.schedule.bias for port in self.fsm.out_signals), default=0)  # type: ignore
        self.soft_reset()
        ret = self.run(data, extra_steps=extra_steps, scheduled=True, output_only=True, n_threads=n_threads)
        if not always_return_dict and len(ret) == 1:
            return next(iter(ret.values()))
        return ret

    def __repr__(self):

        n_regs = self.reg_bits
        combs = _all_combs(self.fsm)
        sum_cost = sum(comb.cost for comb in combs)
        max_comb_delay = max((comb.latency[1] for comb in combs), default=0.0)
        n_comb_block = len(combs)
        INP = '\n     '.join(f'{sig.name}[{sig.size}] ({sig.width} bits)' for sig in self.fsm.inp_signals)
        OUT = '\n     '.join(f'{sig.name}[{sig.size}] ({sig.width} bits)' for sig in self.fsm.out_signals)
        spec = f"""Top Module: {self._prj_name}
====================
INP: {INP}
OUT: {OUT}
max_comb_delay: {max_comb_delay} ns, {n_comb_block} comb blocks
total_cost: {sum_cost}, reg bits: {n_regs}
===================="""

        if self._is_loaded():
            assert self._uuid is not None
            openmp = 'with OpenMP' if self._lib.openmp_enabled() else ''  # type: ignore[attr-defined]
            spec += f'\nEmulator is compiled {openmp} ({self._uuid[-12:]})'
        else:
            spec += '\nEmulator is **not compiled**'
        return spec

    def __del__(self):
        self._destroy()
