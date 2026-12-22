from .canon import canonicalize_fsm
from .const_prop import fold_invariant_lanes, propagate_constants
from .cse import common_subexpression_elimination
from .dyn_bias import unnest_dynamic_bias
from .flatten import flatten_fsm
from .narrow import narrow_internal_signals
from .out_reg import demote_output_regs
from .sanitize import hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident
from .ternary import fuse_fsm_ternary


def general_optimization(fsm):
    fsm = unnest_dynamic_bias(fsm)
    fsm = propagate_constants(fsm)
    fsm = fold_invariant_lanes(fsm)
    fsm = demote_output_regs(fsm)
    fsm = narrow_internal_signals(fsm)
    fsm = canonicalize_fsm(fsm)
    fsm = common_subexpression_elimination(fsm)
    fsm = canonicalize_fsm(fsm)
    return fsm


__all__ = [
    'canonicalize_fsm',
    'common_subexpression_elimination',
    'demote_output_regs',
    'flatten_fsm',
    'fold_invariant_lanes',
    'fuse_fsm_ternary',
    'general_optimization',
    'hdl_unit_reserved',
    'narrow_internal_signals',
    'propagate_constants',
    'sanitize_hdl_fsm',
    'sanitize_hdl_ident',
    'unnest_dynamic_bias',
]
