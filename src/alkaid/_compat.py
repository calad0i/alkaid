import re
from collections.abc import Sequence

from .types import Op, QInterval


def _s32(v: int) -> int:
    return ((int(v) & 0xFFFFFFFF) + 0x80000000) % 0x100000000 - 0x80000000


def _s64(v: int) -> int:
    v = int(v)
    if v > 0x7FFFFFFFFFFFFFFF:
        v -= 0x10000000000000000
    return v


def _op_from_v2_record(record: Sequence) -> Op:
    """Convert one v2 JSON op record to the v3 tuple-address format."""

    id0, id1, opcode, packed_data = int(record[0]), int(record[1]), int(record[2]), _s64(int(record[3]))
    qint = QInterval(*record[4])
    latency, cost = record[5], record[6]

    match opcode:
        case -2:
            op = Op((id0,), opcode, (), qint, latency, cost)
        case -1:
            op = Op((), opcode, (id0,), qint, latency, cost)
        case 0 | 1:
            op = Op((id0, id1), opcode, (packed_data,), qint, latency, cost)
        case 2 | 3:
            op = Op((id0,), opcode, (), qint, latency, cost)
        case 4:
            op = Op((id0,), opcode, (_s32(packed_data), _s32(packed_data >> 32)), qint, latency, cost)
        case 5:
            op = Op((), opcode, (packed_data,), qint, latency, cost)
        case 6:
            op = Op((id0, id1, _s32(packed_data)), opcode, (_s32(packed_data >> 32),), qint, latency, cost)
        case 7:
            op = Op((id0, id1), opcode, (), qint, latency, cost)
        case 8:
            op = Op((id0,), opcode, (packed_data,), qint, latency, cost)
        case 9:
            op = Op((id0,), opcode, (packed_data,), qint, latency, cost)
        case 10:
            op = Op((id0, id1), opcode, (_s32(packed_data), (packed_data >> 56) & 0xFF), qint, latency, cost)
        case _:
            raise ValueError(f'Unknown v2 opcode {opcode}')
    return op


def _op_from_v3_record(record: Sequence) -> Op:
    addr, opcode, payload, qint, latency, cost = record
    return Op(tuple(int(v) for v in addr), int(opcode), tuple(int(v) for v in payload), QInterval(*qint), latency, cost)


def _upgrade_v2_to_v3(data: Sequence) -> list:
    data = list(data)
    data[5] = [_op_from_v2_record(op) for op in data[5]]
    return data


def _upgrade_v3_to_v4(data: Sequence) -> list:
    data = list(data)
    ops = []
    for record in data[5]:
        op = _op_from_v3_record(record)
        if op.opcode == 3:
            op = Op(op.addr, op.opcode, (0,), op.qint, op.latency, op.cost)
        ops.append(op)
    data[5] = ops
    return data


_UPGRADE_STEPS = {
    2: (3, _upgrade_v2_to_v3),
    3: (4, _upgrade_v3_to_v4),
}


def compatible_upgrade_versions() -> tuple[int, ...]:
    return tuple(sorted(_UPGRADE_STEPS))


def upgrade_model_data(data: Sequence, spec_version: int | None, target_version: int) -> list:
    data = list(data)
    while spec_version != target_version:
        if spec_version not in _UPGRADE_STEPS:
            raise ValueError(f'Cannot upgrade ALIR spec version {spec_version} to {target_version}')
        spec_version, upgrade = _UPGRADE_STEPS[spec_version]
        data = upgrade(data)
    return data


_ATTR_ITEM_RE = re.compile(r'([A-Za-z_]\w*)(?:\s*=\s*(?:"([^"]*)"|([+-]?\d(?:_?\d)*)|([A-Za-z_]\w*)))?')
_ATTR_SPLIT_RE = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')


def upgrade_fsm_attrs(attrs: str | dict | None) -> dict[str, str | int | bool]:
    if attrs is None:
        return {}
    if isinstance(attrs, dict):
        return dict(attrs)
    if not isinstance(attrs, str) or re.sub(r'\(\*.*?\*\)', '', attrs, flags=re.DOTALL).strip():
        raise ValueError(f'Malformed FSM signal attrs: {attrs!r}')
    out: dict[str, str | int | bool] = {}
    for body in re.findall(r'\(\*(.*?)\*\)', attrs, flags=re.DOTALL):
        for item in _ATTR_SPLIT_RE.split(body):
            if not (part := item.strip()):
                continue
            m = _ATTR_ITEM_RE.fullmatch(part)
            if m is None:
                raise ValueError(f'Malformed FSM signal attrs: {attrs!r}')
            k, s_val, i_val, id_val = m.groups()
            if s_val is not None:
                out[k] = s_val
            elif i_val is not None:
                out[k] = int(i_val)
            elif id_val in ('true', 'false'):
                out[k] = id_val == 'true'
            else:
                out[k] = id_val if id_val is not None else True
    return out


def _upgrade_fsm_signal_v4(sig: list | None) -> list | None:
    if sig is None:
        return None
    out = list(sig)
    out[3] = _upgrade_fsm_signal_v4(out[3])
    out[8] = upgrade_fsm_attrs(out[8])
    if out[10] is not None:
        out[10] = [_upgrade_fsm_signal_v4(out[10][0]), out[10][1]]
    return out


def _upgrade_fsm_v4_to_v5(data: dict) -> dict:
    extra_raw = data.get('extra_signals', data.get('orphan_signals', ()))
    return {
        'combs': dict(data['logic']),
        'fsms': {
            'fsm_0': {
                'meta': None,
                'logic': {k: k for k in data['logic']},
                'conns': [{k: _upgrade_fsm_signal_v4(v) for k, v in c.items()} for c in data['conns']],
                'signal_order': data['signal_order'],
                'extra_signals': [_upgrade_fsm_signal_v4(s) for s in extra_raw],
                'submodules': {},
                'sub_insts': [],
                'larp': False,
            }
        },
    }


_FSM_UPGRADE_STEPS = {
    4: (5, _upgrade_fsm_v4_to_v5),
}


def compatible_fsm_upgrade_versions() -> tuple[int, ...]:
    return tuple(sorted(_FSM_UPGRADE_STEPS))


def upgrade_fsm_data(data: dict, spec_version: int | None, target_version: int) -> dict:
    while spec_version != target_version:
        if spec_version not in _FSM_UPGRADE_STEPS:
            raise ValueError(f'Cannot upgrade FSM spec version {spec_version} to {target_version}')
        spec_version, upgrade = _FSM_UPGRADE_STEPS[spec_version]
        data = upgrade(data)
    return data
