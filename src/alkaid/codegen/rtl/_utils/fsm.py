from __future__ import annotations

import re
from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ....stateful import FSM
    from ....types import CombLogic


def canon_name(name: str) -> str:
    return re.sub(r'\W|^(?=\d)', '_', name)


def _all_combs(fsm: FSM) -> list[CombLogic]:
    if fsm.larp:
        return []
    return list(dict.fromkeys([*fsm.logic.values(), *(c for sub in fsm.submodules.values() for c in _all_combs(sub))]))


def _apply_default_no_shreg(fsm: FSM) -> FSM:
    if fsm.larp:
        return fsm
    out = copy(fsm)
    out.submodules = {k: _apply_default_no_shreg(sub) for k, sub in fsm.submodules.items()}
    for name in list(out.clocked_regs):
        sig = out._signals[name]
        if not ({k.lower() for k in sig.attrs} & {'shreg_extract', 'srl_style'}):
            u = copy(sig)
            u.attrs = {'shreg_extract': 'no'} | sig.attrs
            out.replace(u.name, u, _in_place=True)
    return out
