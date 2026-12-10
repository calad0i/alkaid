import gzip
import json
from pathlib import Path

from . import cmvm, codegen, converter, stateful, trace, types, typing
from ._version import *  # type: ignore[import-not-found]
from .stateful import FSM
from .types import CombLogic


def load_design(path: str | Path) -> CombLogic | FSM:
    """Load a CombLogic or FSM design from an ALIR JSON or JSON.GZ file."""
    with open(path, 'rb') as fb:
        head = fb.read(2)
        fb.seek(0)
        raw = gzip.decompress(fb.read()) if head == b'\x1f\x8b' else fb.read()
    d = json.loads(raw.decode('utf-8'))
    meta = d.get('meta')
    if meta == 'ALIRFSM':
        return FSM.from_dict(d)
    if meta in ('ALIRModel', 'DAISModel'):
        return CombLogic.from_dict(d)
    raise ValueError(f'Unknown model type: {meta}')


__all__ = ['CombLogic', 'FSM', 'cmvm', 'codegen', 'converter', 'load_design', 'stateful', 'trace', 'types', 'typing']
