"""Graph-invariant canonicalization over FSM signals, logic blocks, connections, and submodules."""

from __future__ import annotations

import re
from collections import Counter
from copy import copy
from itertools import count
from typing import TYPE_CHECKING

from ..ordering import topo_check_and_sort
from .sanitize import _rename_fsm

if TYPE_CHECKING:
    from typing import TypeAlias

    from ...types import CombLogic
    from ..fsm import FSM, Conn, Signal

    _ReadyTree: TypeAlias = tuple[FSM | None, dict[str, '_ReadyTree']]

_AUTO_FSM_RE = re.compile(r'^fsm_\d+$')


def _merge_meta(*metas: str | None) -> str | None:
    parts = dict.fromkeys(p for m in metas if m for p in m.split('; '))
    return '; '.join(parts) or None


def _sub_meta(sub: FSM) -> str | None:
    extra = sub.name if not sub.larp and sub.name and not _AUTO_FSM_RE.fullmatch(sub.name) else None
    return _merge_meta(sub.meta, extra)


def _sig_props(s: Signal, *, keep_mode: bool = True) -> tuple:
    sched = (s.schedule.toggle, s.schedule.period, s.schedule.bias) if s.schedule is not None else ()
    return (
        s.exposed,
        s._precisions,
        s.reg,
        s._rst_to or (),
        sched,
        s.mode if keep_mode else '',
        s.attrs or '',
    )


def _comb_ord(c: CombLogic) -> tuple:
    tabs = () if c.lookup_tables is None else tuple((t.spec.hash, t.spec.inp_width) for t in c.lookup_tables)
    return (
        c.shape,
        tuple(c.inp_shifts),
        tuple(c.out_idxs),
        tuple(c.out_shifts),
        tuple(c.out_negs),
        tuple(c.ops),
        c.carry_size,
        c.adder_size,
        tabs,
    )


def _side_ord(s: Signal | None) -> tuple:
    if s is None:
        return ()
    b = () if s._dynamic_bias is None else (s._dynamic_bias[0].name, s._dynamic_bias[0].view, s._dynamic_bias[1])
    return (s.name, s.view, b)


def _conn_ord(c: Conn) -> tuple:
    return (_side_ord(c.dst), _side_ord(c.src), _side_ord(c.enable_if), _side_ord(c.alt_src))


def _fsm_ord(f: FSM, memo: dict[FSM, tuple]) -> tuple:
    if (res := memo.get(f)) is None:
        res = memo[f] = (
            f.larp,
            f.name if f.larp else '',
            tuple((s.name, _sig_props(s)) for s in (*f.inp_signals, *f.out_signals, *f.orphan_signals)),
            tuple((k, _comb_ord(c)) for k, c in f.logic.items()),
            tuple(_conn_ord(c) for c in f.comb_conns),
            tuple(_conn_ord(c) for c in f.reg_conns),
            tuple((k, _fsm_ord(s, memo)) for k, s in f.submodules.items()),
            tuple((k, tuple(pm.items())) for k, pm in f.sub_insts),
        )
    return res


def _canon_local(fsm: FSM, rename_ports: bool, ord_memo: dict[FSM, tuple]) -> tuple[FSM, dict[str, str], _ReadyTree]:
    canon_subs: dict[str, FSM] = {}
    sub_pms: dict[str, dict[str, str]] = {}
    sub_metas: dict[str, str | None] = {}
    sub_trees: dict[str, _ReadyTree] = {}
    for k, sub in fsm.submodules.items():
        canon_subs[k], sub_pms[k], sub_trees[k] = _canon_local(sub, True, ord_memo)
        sub_metas[k] = _sub_meta(sub)
    sub_rank = {s: i for i, s in enumerate(sorted(set(canon_subs.values()), key=lambda s: _fsm_ord(s, ord_memo)))}

    sigs = fsm.signals
    comb_io = {io for t in fsm.logic for io in (f'INTERNAL_{t}_inp', f'INTERNAL_{t}_outp')}
    orig_ports = (*fsm.inp_signals, *fsm.out_signals)
    port_pos = {s.name: i for i, s in enumerate(orig_ports)}

    nets = list(dict.fromkeys(n for n in (*sigs, *(t for _, pm in fsm.sub_insts for t in pm.values())) if n not in comb_io))
    logic_tags = list(fsm.logic)
    ep_map: dict[str, tuple[int, str]] = {name: (i, '') for i, name in enumerate(nets)}
    for i, tag in enumerate(logic_tags, len(nets)):
        ep_map[f'INTERNAL_{tag}_inp'] = (i, 'i')
        ep_map[f'INTERNAL_{tag}_outp'] = (i, 'o')

    labels: list[tuple] = []
    for name in nets:
        if (s := sigs.get(name)) is None:
            labels.append((-1,))
            continue
        anchor = (
            (0, port_pos[name])
            if (s.exposed and fsm.larp)
            else (1, 0 if s.mode == 'r' else 1)
            if (s.exposed and not rename_ports)
            else (2, 0)
        )
        labels.append((0, anchor, name if (s.exposed and not rename_ports) else '', _sig_props(s, keep_mode=s.exposed)))
    for tag in logic_tags:
        labels.append((1, _comb_ord(fsm.logic[tag])))

    def _ref(side: Signal | None, ns: list[int]) -> tuple:
        if side is None:
            return ()
        u, pin = ep_map[side.name]
        ns.append(u)
        if side._dynamic_bias is None:
            return (pin, side.view, ())
        b, mult = side._dynamic_bias
        bu, bpin = ep_map[b.name]
        ns.append(bu)
        return (pin, side.view, (bpin, b.view, mult))

    rels: list[tuple[tuple, tuple[int, ...]]] = []
    for name in nets:
        if (s := sigs.get(name)) is not None and s.rst_if is not None:
            ns = [ep_map[name][0]]
            rels.append(((0, _ref(s.rst_if, ns)), tuple(ns)))
    for c in fsm.conns:
        ns = []
        rels.append(((1, c.clocked, tuple(_ref(x, ns) for x in (c.src, c.dst, c.enable_if, c.alt_src))), tuple(ns)))
    mapped_pms = [{sub_pms[k][p]: t for p, t in pm.items()} for k, pm in fsm.sub_insts]
    for (k, _), pm_c in zip(fsm.sub_insts, mapped_pms):
        csub = canon_subs[k]
        pts = [ep_map[pm_c[p.name]] for p in (*csub.inp_signals, *csub.out_signals)]
        rels.append(((2, sub_rank[csub], tuple(pin for _, pin in pts)), tuple(u for u, _ in pts)))

    rmap = {m: i for i, m in enumerate(sorted({m for m, _ in rels}))}
    rels_i = [(rmap[m], ns) for m, ns in rels]

    n = len(labels)
    palette = {s: i for i, s in enumerate(sorted(set(labels)))}
    cur = [palette[s] for s in labels]

    def _refine(colors: list[int]) -> list[int]:
        while n:
            inc: list[list[tuple[int, int, tuple[int, ...]]]] = [[] for _ in range(n)]
            for mid, ns in rels_i:
                rsig = tuple(colors[v] for v in ns)
                for pos, u in enumerate(ns):
                    inc[u].append((pos, mid, rsig))
            sigs_u = [(colors[u], tuple(sorted(inc[u]))) for u in range(n)]
            uniq = sorted(set(sigs_u))
            cmap = {s: i for i, s in enumerate(uniq)}
            nxt = [cmap[s] for s in sigs_u]
            if len(uniq) == n or nxt == colors:
                return nxt
            colors = nxt
        return colors

    cur = _refine(cur)
    while len(set(cur)) < n:
        counts = Counter(cur)
        tc = min(c for c, cnt in counts.items() if cnt > 1)
        first = cur.index(tc)
        cur = _refine([c + (c > tc) + (c == tc and u != first) for u, c in enumerate(cur)])

    reserved = set() if rename_ports else {s.name for s in sigs.values() if s.exposed}

    def _fresh(prefix: str):
        for i in count():
            if (cand := f'{prefix}{i}') not in reserved:
                reserved.add(cand)
                yield cand

    p_gen, w_gen, r_gen = _fresh('p'), _fresh('w'), _fresh('r')
    sorted_nets = sorted(nets, key=lambda name: cur[ep_map[name][0]])
    sig_map: dict[str, str] = {}
    for name in sorted_nets:
        s = sigs.get(name)
        if s is not None and s.exposed:
            sig_map[name] = next(p_gen) if rename_ports else name
        elif s is not None and s.reg:
            sig_map[name] = next(r_gen)
        else:
            sig_map[name] = next(w_gen)

    sorted_logic = sorted(logic_tags, key=lambda t: cur[ep_map[f'INTERNAL_{t}_inp'][0]])
    logic_map: dict[str, str] = {}
    c_idx = 0
    for tag in sorted_logic:
        while f'INTERNAL_c{c_idx}_inp' in reserved or f'INTERNAL_c{c_idx}_outp' in reserved:
            c_idx += 1
        nt = logic_map[tag] = f'c{c_idx}'
        c_idx += 1
        sig_map[f'INTERNAL_{tag}_inp'] = f'INTERNAL_{nt}_inp'
        sig_map[f'INTERNAL_{tag}_outp'] = f'INTERNAL_{nt}_outp'

    inst_entries = []
    for (orig_k, _), pm_c in zip(fsm.sub_insts, mapped_pms):
        csub = canon_subs[orig_k]
        ordered_pm = {p.name: sig_map[pm_c[p.name]] for p in (*csub.inp_signals, *csub.out_signals)}
        inst_entries.append(((sub_rank[csub], tuple(ordered_pm.items())), orig_k, ordered_pm))
    inst_entries.sort(key=lambda e: e[0])

    sub_key_map: dict[FSM, str] = {}
    pooled_subs: dict[str, FSM] = {}
    grouped_metas: dict[str, list[str | None]] = {}
    ready_subs: dict[str, _ReadyTree] = {}
    new_inst_list: list[tuple[str, dict[str, str]]] = []
    for _, ok, pm in inst_entries:
        csub = canon_subs[ok]
        if (mk := sub_key_map.get(csub)) is None:
            mk = sub_key_map[csub] = f'm{len(sub_key_map)}'
            pooled_subs[mk] = csub
            grouped_metas[mk] = []
            ready_subs[mk] = sub_trees[ok]
        grouped_metas[mk].append(sub_metas[ok])
        new_inst_list.append((mk, pm))
    new_sub_insts = tuple(new_inst_list)
    new_submodules: dict[str, FSM] = {}
    for mk, csub in pooled_subs.items():
        meta = _merge_meta(*grouped_metas[mk])
        if meta != csub.meta:
            csub = copy(csub)
            csub._has_emu = False
            csub.meta = meta
        new_submodules[mk] = csub

    port_map = {p.name: sig_map[p.name] for p in orig_ports}
    orig_ready: FSM | None = None
    if all(sig_map[n] == n for n in sorted_nets) and sorted_logic == list(fsm.logic):
        orig_sig_order = [
            *(n for n in sorted_nets if n in fsm._signals),
            *(io for t in sorted_logic for io in (f'INTERNAL_{t}_inp', f'INTERNAL_{t}_outp') if io in fsm._signals),
        ]
        orphans_old = {s.name: s for s in fsm.orphan_signals}
        if (
            len(orig_sig_order) == len(fsm._signals)
            and list(fsm._signals) == orig_sig_order
            and tuple(orphans_old[n] for n in sorted_nets if n in orphans_old) == fsm.orphan_signals
            and tuple(topo_check_and_sort(sorted(fsm.comb_conns, key=_conn_ord))) == fsm.comb_conns
            and tuple(sorted(fsm.reg_conns, key=_conn_ord)) == fsm.reg_conns
        ):
            orig_ready = fsm

    ready_tree: _ReadyTree = (orig_ready, ready_subs)
    if (
        orig_ready is not None
        and all(k == v for k, v in logic_map.items())
        and list(new_submodules) == list(fsm.submodules)
        and all(new_submodules[k] is fsm.submodules[k] for k in new_submodules)
        and new_sub_insts == fsm.sub_insts
    ):
        return fsm, port_map, ready_tree

    out = _rename_fsm(fsm, logic_map, sig_map, submodules=new_submodules, sub_insts=new_sub_insts)
    out.logic = {logic_map[t]: out.logic[logic_map[t]] for t in sorted_logic}
    out.comb_conns = tuple(topo_check_and_sort(sorted(out.comb_conns, key=_conn_ord)))
    out.reg_conns = tuple(sorted(out.reg_conns, key=_conn_ord))
    sig_order = [
        *(sig_map[n] for n in sorted_nets if n in sigs),
        *(io for nt in out.logic for io in (f'INTERNAL_{nt}_inp', f'INTERNAL_{nt}_outp')),
    ]
    out._signals = {k: out._signals[k] for k in sig_order if k in out._signals} | out._signals
    orphans_map = {s.name: s for s in out.orphan_signals}
    out.orphan_signals = tuple(orphans_map[sig_map[n]] for n in sorted_nets if sig_map[n] in orphans_map)
    return out, port_map, ready_tree


def _assign_names(root: FSM, root_tree: _ReadyTree) -> FSM:
    used: set[str] = {root.name} if root.name else set()
    metas: dict[FSM, list[str | None]] = {}

    def _scan(node: FSM) -> None:
        for sub in node.submodules.values():
            metas.setdefault(sub, []).append(_sub_meta(sub))
            if sub.larp:
                used.add(sub.name)
            _scan(sub)

    _scan(root)
    c_gen = (s for i in count() if (s := f'c{i}') not in used)
    m_gen = (s for i in count() if (s := f'fsm_{i}') not in used)
    comb_pool: dict[CombLogic, tuple[CombLogic, str]] = {}
    sub_pool: dict[FSM, FSM] = {}

    def _bind(node: FSM, tree: _ReadyTree, target_name: str, target_meta: str | None) -> FSM:
        orig_ready, child_trees = tree
        new_subs: dict[str, FSM] = {}
        for k, sub in node.submodules.items():
            if (psub := sub_pool.get(sub)) is None:
                sname = sub.name if sub.larp else next(m_gen)
                psub = sub_pool[sub] = _bind(sub, child_trees[k], sname, _merge_meta(*metas[sub]))
            new_subs[k] = psub

        exposed = {s.name for s in node.signals.values() if s.exposed}
        logic_map: dict[str, str] = {}
        new_logic: dict[str, CombLogic] = {}
        sig_map: dict[str, str] = {}
        for tag, comb in node.logic.items():
            hit = comb_pool.get(comb)
            if (
                hit is not None
                and (ck := hit[1]) not in new_logic
                and f'INTERNAL_{ck}_inp' not in exposed
                and f'INTERNAL_{ck}_outp' not in exposed
            ):
                pcomb = hit[0]
            else:
                pcomb = hit[0] if hit is not None else comb
                ck = next(s for s in c_gen if f'INTERNAL_{s}_inp' not in exposed and f'INTERNAL_{s}_outp' not in exposed)
                comb_pool.setdefault(comb, (pcomb, ck))
            logic_map[tag] = ck
            new_logic[ck] = pcomb
            if ck != tag:
                sig_map[f'INTERNAL_{tag}_inp'] = f'INTERNAL_{ck}_inp'
                sig_map[f'INTERNAL_{tag}_outp'] = f'INTERNAL_{ck}_outp'

        tname = target_name or next(m_gen)
        if (
            orig_ready is not None
            and orig_ready.name == tname
            and orig_ready.meta == target_meta
            and list(orig_ready.logic) == list(new_logic)
            and all(orig_ready.logic[k] is new_logic[k] for k in new_logic)
            and list(orig_ready.submodules) == list(new_subs)
            and all(orig_ready.submodules[k] is new_subs[k] for k in new_subs)
            and orig_ready.sub_insts == node.sub_insts
        ):
            return orig_ready
        if sig_map:
            out = _rename_fsm(node, logic_map, sig_map, submodules=new_subs, sub_insts=node.sub_insts)
            out.name, out.meta, out.logic = tname, target_meta, new_logic
            out.comb_conns = tuple(topo_check_and_sort(sorted(out.comb_conns, key=_conn_ord)))
            out.reg_conns = tuple(sorted(out.reg_conns, key=_conn_ord))
            sig_order = [
                *(k for k in node._signals if not (k.startswith('INTERNAL_') and k.endswith(('_inp', '_outp')))),
                *(io for nt in new_logic for io in (f'INTERNAL_{nt}_inp', f'INTERNAL_{nt}_outp')),
            ]
            out._signals = {k: out._signals[k] for k in sig_order if k in out._signals} | out._signals
            return out
        if (
            node.name == tname
            and node.meta == target_meta
            and all(new_subs[k] is node.submodules[k] for k in new_subs)
            and all(new_logic[k] is node.logic[k] for k in new_logic)
        ):
            return node
        out = copy(node)
        out._has_emu = False
        out.name, out.meta, out.submodules, out.logic = tname, target_meta, new_subs, new_logic
        return out

    return _bind(root, root_tree, root.name, root.meta)


def canonicalize_fsm(fsm: FSM) -> FSM:
    """Return a canonically named and ordered ``FSM`` invariant to internal naming and construction order."""
    croot, _, tree = _canon_local(fsm, False, {})
    return _assign_names(croot, tree)
