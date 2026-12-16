from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from ...trace.passes import add_surrogate, dead_code_elimin, fuse_ternary_adders
from .cse import common_subexpression_elimination

if TYPE_CHECKING:
    from ..fsm import FSM


def fuse_fsm_ternary(fsm: FSM) -> FSM:
    if fsm.larp:  # larp fsms internals are emulation only so no point
        return fsm
    subs = {k: fuse_fsm_ternary(sub) for k, sub in fsm.submodules.items()}
    logic = {
        name: add_surrogate(dead_code_elimin(fuse_ternary_adders(comb), keep_dead_inputs=True), _skip_op8_cost=True)
        for name, comb in fsm.logic.items()
    }
    if logic == fsm.logic and all(subs[k] is fsm.submodules[k] for k in subs):
        return fsm
    out = copy(fsm)
    out._has_emu = False
    out.logic = logic
    out.submodules = subs
    return common_subexpression_elimination(out)
