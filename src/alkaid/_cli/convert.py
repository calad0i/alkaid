import argparse
import json
from pathlib import Path

import numpy as np

from alkaid.codegen import HLSModel, RTLModel
from alkaid.converter import trace_model
from alkaid.trace import HWConfig, trace
from alkaid.trace.ops import quantize
from alkaid.trace.passes import optimize
from alkaid.types import CombLogic


def to_alkaid(
    model_path: Path,
    path: Path,
    n_test_sample: int,
    period: float,
    unc: float,
    flavor: str,
    latency_cutoff: int,
    part_name: str,
    verbose: int = 1,
    rtl_validation: bool = False,
    hwconf: tuple[int, int, int] = (1, 1, -1),
    hard_dc: int = 5,
    openmp: bool = True,
    n_threads: int = 4,
    metadata=None,
    inputs_kif: tuple[int, int, int] | None = None,
    xls_opt: bool = False,
    default_no_shreg: bool = True,
    opt: bool = True,
    n_stages: int = -1,
    no_ternary: bool = False,
    soft_hierarchy_hint: bool = False,
):

    if flavor == 'auto':
        if path.suffix == '.json':
            flavor = 'json'
        elif path.suffixes[-2:] == ['.json', '.gz']:
            flavor = 'json.gz'
        else:
            flavor = 'verilog'

    if model_path.suffix in {'.h5', '.keras'}:
        import zipfile

        import h5py
        import keras

        if model_path.suffix == '.keras':
            with zipfile.ZipFile(model_path, 'r') as z:
                with z.open('config.json') as f:
                    config = json.load(f)
            base_modules = {layer['module'].split('.', 1)[0] for layer in config['config']['layers']}
        else:
            with h5py.File(model_path, 'r', locking=False) as f:
                ver_str: str = f.attrs['keras_version']  # type: ignore
                keras_version = tuple(map(int, ver_str.split('.')))
                assert keras_version >= (3, 0), f'Model defined in keras={keras_version}, keras>=3.0 required'
                config = json.loads(f.attrs['model_config'])  # type: ignore
            base_modules = {
                layer['class_name'].split('>', 1)[0] for layer in config['config']['layers'] if '>' in layer['class_name']
            }
        for base_module in base_modules:
            try:
                __import__(base_module)
            except ImportError:
                pass

        model: keras.Model = keras.models.load_model(model_path, compile=False)  # type: ignore
        if verbose > 1:
            model.summary()
        inp, out = trace_model(model, HWConfig(*hwconf), {'hard_dc': hard_dc}, verbose > 1, inputs_kif=inputs_kif)
        comb = trace(inp, out, optimize=opt)

    elif model_path.suffix == '.json' or ''.join(model_path.suffixes) == '.json.gz':
        try:
            comb = CombLogic.load(model_path)
        except Exception as e:
            raise RuntimeError(f'Failed to load CombLogic from {model_path}: {e}')
        if opt:
            comb = optimize(comb)
        model = None  # type: ignore

    else:
        raise ValueError(f'Unsupported model file format: {model_path}')

    if flavor in ('json', 'json.gz'):
        if verbose > 1:
            print('Saving ALIR model...')
        comb.save(path)
        if verbose > 1:
            print('ALIR model saved')
        return

    if flavor in ('verilog', 'vhdl'):
        if n_stages > 0:
            latency_cutoff = -1
        da_model = RTLModel(
            comb,
            path,
            'model',
            flavor=flavor,
            latency_cutoff=latency_cutoff,
            print_latency=True,
            clock_uncertainty=unc / 100,
            clock_period=period,
            part_name=part_name,
            n_stages=n_stages,
            ternary_fuse=not no_ternary,
            soft_hierarchy_hint=soft_hierarchy_hint,
        )
        da_model.write(metadata, xls_opt=xls_opt, default_no_shreg=default_no_shreg)
    else:
        da_model = HLSModel(
            comb,
            path,
            'model',
            flavor=flavor,
            print_latency=True,
            clock_uncertainty=unc / 100,
            clock_period=period,
            part_name=part_name,
            ternary_fuse=not no_ternary,
        )
        da_model.write(metadata)
    if verbose > 1:
        print(da_model)
        print('Model written')

    if not n_test_sample:
        return

    if model is not None:
        data_in = [np.random.rand(n_test_sample, *inp.shape[1:]).astype(np.float32) * 1024 - 512 for inp in model.inputs]
        if inputs_kif is not None:
            data_in = [quantize(_data_in, *inputs_kif) for _data_in in data_in]
        if len(data_in) == 1:
            data_in = data_in[0]
        y_keras = model.predict(data_in, batch_size=16384, verbose=0)  # type: ignore

        if isinstance(y_keras, list):
            y_keras = np.concatenate([y.reshape(n_test_sample, -1) for y in y_keras], axis=1)
        else:
            y_keras = y_keras.reshape(n_test_sample, -1)
        y_comb = comb.predict(data_in, n_threads=n_threads)

        total = y_comb.size
        mask = y_comb != y_keras
        ndiff = np.sum(mask)
        if ndiff:
            n_nonzero = np.sum(y_keras != 0)
            abs_diff = np.abs(y_comb - y_keras)[mask]
            rel_diff = abs_diff / (np.abs(y_keras[np.where(mask)]) + 1e-6)

            max_diff, max_rel_diff = np.max(abs_diff), np.max(rel_diff)
            mean_diff, mean_rel_diff = np.mean(abs_diff), np.mean(rel_diff)
            print(
                f'[WARNING] {ndiff}/{total} ({n_nonzero}) mismatches ({max_diff=}, {max_rel_diff=}, {mean_diff=}, {mean_rel_diff=})'
            )
        else:
            max_diff = max_rel_diff = mean_diff = mean_rel_diff = 0.0
            if verbose:
                print(f'[INFO] ALIR simulation passed: [0/{total}] mismatches.')
        with open(path / 'mismatches.json', 'w') as f:
            json.dump(
                {
                    'n_total': int(total),
                    'n_mismatch': int(ndiff),
                    'max_diff': float(max_diff),
                    'max_rel_diff': float(max_rel_diff),
                    'mean_diff': float(mean_diff),
                    'mean_rel_diff': float(mean_rel_diff),
                },
                f,
            )
    else:
        if not rtl_validation:
            return
        data_in = np.random.rand(n_test_sample, comb.shape[0]).astype(np.float32) * 64 - 32
        y_comb = comb.predict(data_in, n_threads=n_threads)
        total = y_comb.size

    if not rtl_validation:
        return

    if verbose > 1:
        print('Verilating...')
    for _ in range(3):
        try:
            if isinstance(da_model, RTLModel):
                da_model._compile(openmp=openmp, _env={'VERILATOR_FLAGS': ''})
            else:
                da_model._compile(openmp=openmp)
            break
        except RuntimeError:
            pass

    y_alkaid = da_model.predict(data_in, n_threads=n_threads)
    if not np.all(y_comb == y_alkaid):
        raise RuntimeError(f'[CRITICAL ERROR] RTL validation failed: {np.sum(y_comb != y_alkaid)}/{total} mismatches!')
    if verbose:
        if flavor in ('verilog', 'vhdl'):
            print(f'[INFO]  RTL validation passed: [0/{total}] mismatches.')
        else:
            print(f'[INFO] FUNC validation passed: [0/{total}] mismatches.')


def convert_main(args):
    hw_conf = tuple(args.hw_config)
    if args.metadata is not None:
        with open(args.metadata) as f:
            metadata = json.load(f)
    else:
        metadata = None

    to_alkaid(
        args.model,
        args.outdir,
        args.n_test_sample,
        args.clock_period,
        args.clock_uncertainty,
        latency_cutoff=args.latency_cutoff,
        part_name=args.part_name,
        flavor=args.flavor,
        verbose=args.verbose,
        rtl_validation=args.validate_rtl,
        hwconf=hw_conf,
        hard_dc=args.delay_constraint,
        openmp=not args.no_openmp,
        n_threads=args.n_threads,
        metadata=metadata,
        inputs_kif=args.inputs_kif,
        xls_opt=args.xls_opt,
        default_no_shreg=not args.shreg,
        opt=not args.no_opt,
        n_stages=args.n_stages,
        no_ternary=args.no_ternary,
        soft_hierarchy_hint=args.soft_hierarchy_hint,
    )


def _add_convert_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        'model', type=Path, help='Path to a Keras model (.h5 or .keras) or serialized ALIR model (.json or .json.gz)'
    )
    parser.add_argument('outdir', type=Path, help='Output directory')
    parser.add_argument('--n-test-sample', '-n', type=int, default=131072, help='Number of test samples for validation')
    parser.add_argument('--clock-period', '-c', type=float, default=5.0, help='Clock period in ns')
    parser.add_argument('--clock-uncertainty', '-unc', type=float, default=10.0, help='Clock uncertainty in percent')
    parser.add_argument(
        '--flavor',
        type=str,
        default='auto',
        choices=['auto', 'json', 'json.gz', 'verilog', 'vhdl', 'vitis', 'hlslib', 'oneapi'],
        help='Flavor for alkaid model. "auto" will choose json or json.gz based on output name, or Verilog otherwise.',
    )
    parser.add_argument('--latency-cutoff', '-lc', type=float, default=5, help='Latency cutoff for pipelining')
    parser.add_argument('--part-name', '-p', type=str, default='xcvu13p-flga2577-2-e', help='FPGA part name')
    parser.add_argument('--verbose', '-v', default=1, type=int, help='Set verbosity level (0: silent, 1: info, 2: debug)')
    parser.add_argument(
        '--validate-rtl',
        '-vr',
        action='store_true',
        help='Validate RTL by Verilator (and GHDL). If target is HLS, cc compilation with headers will be done instead.',
    )
    parser.add_argument('--n-threads', '-j', type=int, default=4, help='Number of threads for compilation and ALIR simulation')
    parser.add_argument('--metadata', '-meta', type=str, default=None, help='Path to metadata JSON file to be included')
    parser.add_argument(
        '--hw-config',
        '-hc',
        type=int,
        nargs=3,
        metavar=('ACCUM_SIZE', 'ADDER_SIZE', 'CUTOFF'),
        default=[1, 1, -1],
        help='Size of accumulator and adder, and cutoff threshold during tracing. No need to modify unless you know what you are doing.',
    )
    parser.add_argument('--delay-constraint', '-dc', type=int, default=5, help='Delay constraint for each CMVM block')
    parser.add_argument(
        '--no-openmp',
        '--no-omp',
        action='store_true',
        help='Disable OpenMP in RTL simulation; no effect if --validate-rtl is not set',
    )
    parser.add_argument(
        '--inputs-kif',
        '-ikif',
        type=int,
        nargs=3,
        default=None,
        help='Input precision in KIF format (keep_neg, int bits, frac bits), if known.',
    )
    parser.add_argument(
        '--n-stages',
        '-ns',
        type=int,
        default=-1,
        help='Number of pipeline stages for pipelining. If set to positive, it will override latency cutoff and pipeline into exactly this many stages.',
    )
    parser.add_argument(
        '--xls-opt',
        '-xopt',
        action='store_true',
        help='Use XLS for Verilog generation. Requires xls-python and only applies when --flavor is set to verilog.',
    )
    parser.add_argument(
        '--shreg',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Allow shift-register (SRL) extraction on pipeline registers (default: --no-shreg, emitting shreg_extract="no").',
    )
    parser.add_argument(
        '--no-opt',
        action='store_true',
        help='Disable optimization pass on the traced CombLogic before code generation. IR without optimization is usually not ready for code generation and will likely cause errors. Only use this if you know what you are doing.',
    )
    parser.add_argument(
        '--soft-hierarchy-hint',
        '-shh',
        action='store_true',
        help='Apply Vivado KEEP_HIERARCHY SOFT to ternary sums. May reduce area at the cost of timing.',
    )
    parser.add_argument(
        '--no-ternary',
        action='store_true',
        help='Disable ternary adder fusion optimization pass in codegen',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert Keras or serialized ALIR models to alkaid RTL/HLS projects')
    _add_convert_args(parser)
    args = parser.parse_args()
    convert_main(args)
