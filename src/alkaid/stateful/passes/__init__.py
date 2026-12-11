from .const_prop import fold_invariant_lanes, propagate_constants
from .cse import common_subexpression_elimination
from .flatten import flatten_fsm
from .out_reg import demote_output_regs
from .sanitize import hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident


def general_optimization(fsm):
    fsm = propagate_constants(fsm)
    fsm = fold_invariant_lanes(fsm)
    fsm = common_subexpression_elimination(fsm)
    fsm = demote_output_regs(fsm)
    return fsm


__all__ = [
    'demote_output_regs',
    'flatten_fsm',
    'fold_invariant_lanes',
    'hdl_unit_reserved',
    'common_subexpression_elimination',
    'propagate_constants',
    'sanitize_hdl_fsm',
    'sanitize_hdl_ident',
    'general_optimization',
]
