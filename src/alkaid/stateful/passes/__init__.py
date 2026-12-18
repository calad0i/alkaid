from .canon import canonicalize_fsm
from .const_prop import fold_invariant_lanes, propagate_constants
from .cse import common_subexpression_elimination
from .flatten import flatten_fsm
from .out_reg import demote_output_regs
from .sanitize import hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident
from .ternary import fuse_fsm_ternary


def general_optimization(fsm):
    fsm = propagate_constants(fsm)
    fsm = fold_invariant_lanes(fsm)
    fsm = demote_output_regs(fsm)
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
    'propagate_constants',
    'sanitize_hdl_fsm',
    'sanitize_hdl_ident',
]
