"""A context into a model's weights, without gradients: compile() solves the MLP output projections in closed form so
that the model, reading nothing, answers as it does with the context. Where to edit, and how to tell whether it
worked, is the job of the bitsy-readout-loop skill (skills/bitsy-readout-loop): place each edit from the depth readout
and read again after every solve."""
import logging

from bitsy.models import _Stop, _is_units, _trim

_GRAM_BLOCK = 1024
log = logging.getLogger(__name__)


def compile(m, jobs, keep, only=None, epochs=1, neurons=None, rows='all', first_epoch='stream', rank=None, weight=3.0,
            ridge=1e-4, batch=8):
    """Put a context into the weights of m (a Local) without gradients; m itself is written (the changes are
    forward hooks on its projections, kept in m._changes) and returned. Local.compile passes a copy and folds the
    changes into that copy's weights (fold(): W += dW, hooks removed), so the caller's model is unchanged; with
    copy=False it returns self, hooked (a model that is already hooked has its changes folded first, so each
    projection carries one hook).

    jobs: (context, queries) as in sweep(), or (context, queries, kept), where kept is the part of the context that
    stays in the prompt (read in both readings, so only the rest goes into the weights). Each query is read with its
    context by m and without it by the model being written, and each selected MLP output projection, shallowest first,
    is solved in closed form (least squares on its inputs) so that its block's output without the context moves to its
    output with it on the query rows, while keep, texts or token-id lists read with no context, stays where m puts it.
    keep is required: use hundreds of passages, including text like the deployed traffic that the context should not
    change. weight: a query row's weight against one keep row. only: e.g. m.block('mlp', range(19, 28)); blocks must
    add the MLP output to the stream unchanged (Llama, Qwen, Mistral, GPT-2, GPT-NeoX).

    rows: 'all' fits every row from each query's cue on; 'answers' only the rows that predict answer tokens.
    neurons: change only that many inputs of each projection, those whose change alone would lower the objective most,
    ||B[:, j]||^2 / (G[j, j] + ridge), solved jointly; the inputs chosen in the first epoch are kept.
    epochs: the first gives each layer an equal share of the gap left to the selected layers from it on; later ones
    re-solve each layer for the whole gap left. first_epoch='original' (epochs >= 2) solves the first epoch of every
    layer on m's own reading instead of the stream as earlier layers leave it, which is faster and in the worked run
    as good; later epochs are unchanged. rank bounds each change (reduced-rank regression). ridge: relative to the mean
    key energy. batch: rows read at once.

    The Grams are float64 (float32 rounding reaches the ridge on long workloads). keep's Gram at the first layer, and
    with first_epoch='original' at every layer, depends on m and keep alone, so it is cached on m for the next compile.

    Returns m, whose .written gives the projections changed, the rank applied, each change's norm relative to
    its weights and, with neurons, each projection's chosen inputs, their drop in the objective and the sum of their
    single drops. The drop is measured at that layer: later layers can undo it, so judge an edit by its answers."""
    T = m.T
    keep = list(keep) if _is_units(keep) else [keep]
    if epochs < 1 or weight <= 0 or ridge <= 0 or batch < 1 or (rank is not None and rank < 1) or \
            (neurons is not None and neurons < 1):
        raise ValueError('need epochs >= 1, weight > 0, ridge > 0, batch >= 1, rank >= 1 and neurons >= 1')
    if rows not in ('all', 'answers'):
        raise ValueError("rows is 'all' or 'answers'")
    if first_epoch not in ('stream', 'original') or (first_epoch == 'original' and epochs < 2):
        raise ValueError("first_epoch is 'stream' or 'original'; 'original' needs epochs >= 2, as the later epochs "
                         "correct for the other layers' changes")
    c = m
    if getattr(c, '_hooks', None):
        # an earlier copy=False write: fold it (W0 and summed dW kept for restore()), so one hook per projection
        # carries this call's dW
        fold(c)
    hooked = {}
    sites, orig, new = c._mlp_outputs(only), dict(m.lm.named_modules()), dict(c.lm.named_modules())
    if not sites:
        raise ValueError("compile writes MLP output projections: select some, e.g. only=block('mlp', range(8, 16))")
    scaled = getattr(m.lm.config, 'residual_multiplier', 1.0) not in (None, 1, 1.0)
    normed = any(n.startswith(blk + '.') and ('post_feedforward' in n or 'post_mlp' in n)
                 for n in new for _, blk, _, _ in sites)
    if scaled or normed:
        raise ValueError('compile needs blocks that add the MLP output to the residual unchanged; this model '
                         'normalises or scales it first')
    keep_ids = [[m.bos] + m.enc(t)[:m.window - 1] for t in keep]
    if all(len(x) < 2 for x in keep_ids):
        raise ValueError('keep is required: without it nothing holds ordinary text in place')
    grams = m.__dict__.setdefault('_keep_grams', {})
    keys = {name: _gram_key(m, keep_ids, name) for _, _, name, _ in sites}
    first_key = keys[sites[0][2]]
    if first_epoch == 'original':
        _site_grams(m, keep_ids, [st for st in sites if keys[st[2]] not in grams], keys, batch)
    skip_keep = len(sites) == 1 and first_key in grams
    answers = rows == 'answers'

    # the targets, read once: each job's context once with its cache reused for every query; each target is the
    # block's output at the query rows, on the CPU, one tensor per site and batch
    points = [(orig[blk], 'out') for _, blk, _, _ in sites]
    goals, pending, wo_ids, wo_at = [], [], [], []
    for job in jobs:
        qs = [m._split(q) for q in job[1]]
        if answers:
            qs = [(cue, ans) for cue, ans in qs if ans]
        if not qs:
            continue
        room = m.window - max(len(cu) + len(a) for cu, a in qs)
        a, b = m._ctx(job[0], room), m._ctx(job[2] if len(job) > 2 else None, room)
        for (cue, _), row in zip(qs, _goals(m, a, [cue + ans for cue, ans in qs], points)):
            skip = max(len(cue) - 1, 0) if answers else 0
            pending.append([x[skip:] for x in row])
            if len(pending) == batch:
                goals.append([T.cat([r[i] for r in pending]) for i in range(len(points))])
                pending.clear()
        for cue, ans in qs:
            wo_ids.append(b + cue + ans)
            wo_at.append(len(b) + (max(len(cue) - 1, 0) if answers else 0))
    if pending:
        goals.append([T.cat([r[i] for r in pending]) for i in range(len(points))])
    if not wo_ids:
        raise ValueError('need at least one query' + (' with an answer' if answers else ''))

    # the rows are read once up to the first site and then carried one block at a time; every batch keeps the stream
    # entering the first site and the arguments the model gives each block
    stack = sites[0][1].rsplit('.', 1)[0]
    first_l, last_l = sites[0][0], sites[-1][0]
    groups = []
    for current, c_at, wt, is_query in ((wo_ids, wo_at, weight, True),) + \
            (() if skip_keep else ((keep_ids, [1] * len(keep_ids), 1.0, False),)):
        for s0 in range(0, len(current), batch):
            h, calls, valid, outs = _start(m, current[s0:s0 + batch], c_at[s0:s0 + batch], orig[stack], first_l, last_l,
                                           () if is_query else [site[0] for site in sites])
            groups.append(dict(h=h, calls=calls, valid=valid, wt=wt, query=is_query, rows=current[s0:s0 + batch],
                               goal=goals[s0 // batch] if is_query else outs))

    changes, layers, chosen = {}, new[stack], {}

    def solve(G, B, r):
        A = G.clone()
        A.diagonal().add_(r)
        if ridge < 1e-2:
            return T.cholesky_solve(B.T, T.linalg.cholesky(A)).T
        d = A.diagonal().rsqrt()
        Ls, info = T.linalg.cholesky_ex((A * d[:, None] * d[None, :]).float())
        if int(info) != 0:
            log.warning('F32 cholesky_ex info %d: fp64 fallback', int(info))
            return T.cholesky_solve(B.T, T.linalg.cholesky(A)).T
        Xs = T.cholesky_solve((B.T * d[:, None]).float(), Ls).to(A.dtype)
        return (Xs * d[:, None]).T

    def write(name, mod, dW):
        changes[name] = dW.float()
        if name not in hooked:
            hooked[name] = mod.register_forward_hook(
                lambda md, args, out, name=name: out + args[0] @ changes[name].T.to(args[0].dtype))

    def fit(i, part, stream):
        """Solve site i on the stream entering its block and write it. With neurons the Gram is built on the chosen
        inputs only (chosen, the first time, from a read for its diagonal and B); and the block's output and chosen
        inputs are kept, so the stream moves past the site by the change times them, without reading the block again."""
        li, blk, name, mod = sites[i]
        conv = type(mod).__name__ == 'Conv1D'
        d_out, d_in = mod.weight.shape[::-1] if conv else mod.weight.shape
        sel = neurons is not None and neurons < d_in
        cols = chosen[name]['columns'] if sel and name in chosen else None
        cached = i == 0
        state = dict(build=cached and first_key not in grams)
        Gk = T.zeros(d_in, d_in, dtype=T.float64, device=m.device) if state['build'] else None
        store = sel and i + 1 < len(sites)
        seen, kept = {}, {}
        hook = mod.register_forward_pre_hook(lambda mod, args: seen.__setitem__('k', args[0]))

        def reads():
            for j, (g, h) in enumerate(zip(groups, stream)):
                if cached and not g['query'] and not state['build']:
                    continue
                with T.no_grad():
                    out = _apply(layers[li], h.to(m.device), _move(T, g['calls'][li], m.device))
                yield j, g, out, seen['k']

        def scales(g):
            return g['wt'], g['wt'] * (part if g['query'] else 1.0)

        def gap(g, out):
            return (g['goal'][i].to(m.device).float() - out[g['valid']].float()).double()

        def keep_gram():
            if state['build']:
                grams[first_key] = _gram_fill(Gk)
                state['build'] = False
            return grams[first_key].to(m.device).clone()

        try:
            if not sel:
                G = T.zeros(d_in, d_in, dtype=T.float64, device=m.device)
                B = T.zeros(d_out, d_in, dtype=T.float64, device=m.device)
                for _, g, out, k in reads():
                    kv = k[g['valid']].double()
                    if cached and not g['query']:
                        _gram_add(Gk, kv)
                        continue
                    wg, wb = scales(g)
                    _gram_add(G, kv, wg)
                    _rhs_add(B, gap(g, out) * wb, kv, ridge < 1e-2)
                _gram_fill(G)
                if cached:  # keep rows sit at m's outputs less the change so far: their gap is -dW k
                    Gkd = keep_gram()
                    G.add_(Gkd)
                    if name in changes:
                        B.sub_(changes[name].double().to(m.device) @ Gkd)
                dW = solve(G, B, ridge * float(G.diagonal().mean()))
            else:
                diag = T.zeros(d_in, dtype=T.float64, device=m.device)
                if cols is None:  # each input's single drop needs only G's diagonal and B
                    B = T.zeros(d_out, d_in, dtype=T.float64, device=m.device)
                    for _, g, out, k in reads():
                        kv = k[g['valid']].double()
                        if cached and not g['query']:
                            _gram_add(Gk, kv)
                            continue
                        wg, wb = scales(g)
                        diag.add_((kv * kv * wg).sum(0))
                        _rhs_add(B, gap(g, out) * wb, kv, ridge < 1e-2)
                    if cached:
                        Gkd = keep_gram()
                        diag.add_(Gkd.diagonal())
                        if name in changes:
                            B.sub_(changes[name].double().to(m.device) @ Gkd)
                    score = B.pow(2).sum(0) / (diag + ridge * float(diag.mean()))
                    cols = T.topk(score, neurons).indices.sort().values
                    chosen[name] = dict(columns=cols, single=float(score[cols].sum()))
                    B, have_b = B[:, cols].contiguous(), True
                else:
                    B, have_b = T.zeros(d_out, len(cols), dtype=T.float64, device=m.device), False
                G = T.zeros(len(cols), len(cols), dtype=T.float64, device=m.device)
                for j, g, out, k in reads():
                    kv = k[g['valid']].double()
                    if cached and not g['query']:
                        _gram_add(Gk, kv)
                        continue
                    wg, wb = scales(g)
                    kc = kv[:, cols]
                    _gram_add(G, kc, wg)
                    if not have_b:
                        diag.add_((kv * kv * wg).sum(0))
                        B.add_((gap(g, out) * wb).T @ kc)
                    if store:
                        kept[j] = (out, k[..., cols])
                _gram_fill(G)
                if cached:
                    Gkd = keep_gram()
                    Gc = Gkd[cols][:, cols]
                    G.add_(Gc)
                    if not have_b:
                        diag.add_(Gkd.diagonal())
                        if name in changes:
                            B.sub_(changes[name][:, cols].double().to(m.device) @ Gc)
                dWc = solve(G, B, ridge * float(diag.mean()))
                chosen[name].setdefault('drop', float((dWc * B).sum()))
                dW = T.zeros(d_out, d_in, dtype=T.float64, device=m.device)
                dW[:, cols] = dWc
        finally:
            hook.remove()
        if name in changes:
            dW += changes[name].double()
        if rank is not None and rank < min(dW.shape):
            M = dW[:, cols] @ G @ dW[:, cols].T if sel else dW @ G @ dW.T
            U = T.linalg.eigh(M)[1][:, -rank:]
            dW = U @ (U.T @ dW)
        def wcols():
            w = mod.weight.detach()
            return (w[cols].T if conv else w[:, cols]).float()
        was = wcols() if store else None
        write(name, mod, dW)
        return dict(kept=kept, delta=wcols() - was) if store else None

    def original_epoch():
        """The first epoch on m's reading: every site solved on its inputs and gap as m reads the queries, each for an
        equal share of its own gap, from one read for B and the Gram's diagonal and one for the Gram on the chosen
        inputs (one read in all without neurons); keep at m's reading has no gap and its cached Gram."""
        acc = {}
        for _, _, name, mod in sites:
            d_out, d_in = mod.weight.shape[::-1] if type(mod).__name__ == 'Conv1D' else mod.weight.shape
            sel = neurons is not None and neurons < d_in
            acc[name] = dict(sel=sel, diag=T.zeros(d_in, dtype=T.float64, device=m.device),
                             B=T.zeros(d_out, d_in, dtype=T.float64, device=m.device),
                             G=None if sel else T.zeros(d_in, d_in, dtype=T.float64, device=m.device))

        def halt(mod, args, out):
            raise _Stop

        def sweep(first_read):
            seen = {}
            hooks = [orig[name].register_forward_pre_hook(
                lambda mod, args, name=name: seen.__setitem__(('k', name), args[0]))
                     for _, _, name, _ in sites]
            hooks += [orig[blk].register_forward_hook(
                lambda mod, args, out, name=name: seen.__setitem__(
                    ('out', name), out[0] if isinstance(out, tuple) else out))
                for _, blk, name, _ in sites]
            hooks.append(orig[sites[-1][1]].register_forward_hook(halt))
            try:
                for g in groups:
                    if not g['query']:
                        continue
                    rws = g['rows']
                    ids = T.full((len(rws), max(map(len, rws))), m.sep, dtype=T.long, device=m.device)
                    mask = T.zeros_like(ids)
                    for r, x in enumerate(rws):
                        ids[r, :len(x)] = T.tensor(x, device=m.device)
                        mask[r, :len(x)] = 1
                    try:
                        with T.no_grad():
                            m.lm.base_model(input_ids=ids, attention_mask=mask, use_cache=False)
                    except _Stop:
                        pass
                    wg = g['wt']
                    for i, (_, _, name, _) in enumerate(sites):
                        a = acc[name]
                        kv = seen[('k', name)][g['valid']].double()
                        if first_read or not a['sel']:
                            a['diag'].add_((kv * kv * wg).sum(0))
                            d = (g['goal'][i].to(m.device).float() - seen[('out', name)][g['valid']].float()).double()
                            a['B'].add_((d * (wg / len(sites))).T @ kv)
                            if not a['sel']:
                                _gram_add(a['G'], kv, wg)
                        else:
                            _gram_add(a['G'], kv[:, a['cols']], wg)
                    seen.clear()
            finally:
                for hk in hooks:
                    hk.remove()

        sweep(True)
        for name, a in acc.items():
            Gk = grams[keys[name]].to(m.device).clone()
            a['diag'].add_(Gk.diagonal())
            a['r'] = ridge * float(a['diag'].mean())
            if a['sel']:
                score = a['B'].pow(2).sum(0) / (a['diag'] + a['r'])
                a['cols'] = T.topk(score, neurons).indices.sort().values
                chosen[name] = dict(columns=a['cols'], single=float(score[a['cols']].sum()))
                a['B'] = a['B'][:, a['cols']].contiguous()
                a['G'] = T.zeros(len(a['cols']), len(a['cols']), dtype=T.float64, device=m.device)
                a['Gk'] = Gk[a['cols']][:, a['cols']].clone()
            else:
                a['Gk'] = Gk
            del Gk
        if any(a['sel'] for a in acc.values()):
            sweep(False)
        for _, _, name, mod in sites:
            a = acc.pop(name)
            G = _gram_fill(a['G']).add_(a['Gk'])
            dWc = solve(G, a['B'], a['r'])
            if a['sel']:
                chosen[name].setdefault('drop', float((dWc * a['B']).sum()))
                dW = T.zeros(dWc.shape[0], a['diag'].shape[0], dtype=T.float64, device=m.device)
                dW[:, a['cols']] = dWc
            else:
                dW = dWc
            if rank is not None and rank < min(dW.shape):
                U = T.linalg.eigh(dWc @ G @ dWc.T)[1][:, -rank:]
                dW = U @ (U.T @ dW)
            write(name, mod, dW)

    for epoch in range(epochs):
        if epoch == 0 and first_epoch == 'original':
            original_epoch()
            continue
        stream = [g['h'] for g in groups]
        for i, (li, _, _, _) in enumerate(sites):
            moved = fit(i, 1.0 / (len(sites) - i) if epoch == 0 else 1.0, stream)
            if i + 1 < len(sites):  # on to the next site: this block's output with its change, then any blocks between
                with T.no_grad():
                    for j, g in enumerate(groups):
                        if moved is not None and j in moved['kept']:
                            out, kc = moved['kept'].pop(j)
                            h, b0 = (out.float() + kc.float() @ moved['delta'].T).to(out.dtype), li + 1
                        else:
                            h, b0 = stream[j].to(m.device).clone(), li
                        for b in range(b0, sites[i + 1][0]):
                            h = _apply(layers[b], h, _move(T, g['calls'][b], m.device))
                        stream[j] = h
                del moved

    size = {name: orig[name].weight.detach().double().norm() for name in changes}
    c.written = dict(projections=[name for _, _, name, _ in sites],
                     rank=rank if rank is not None and any(rank < min(d.shape) for d in changes.values()) else None,
                     relative={name: float(d.double().norm() / size[name]) for name, d in changes.items()},
                     neurons={n: dict(v, columns=v['columns'].tolist()) for n, v in chosen.items()})
    c._changes = changes
    c._hooks = hooked
    return c


def _gram_key(m, keep_ids, name):
    """Cache key for keep's Gram at projection name: m's weights as they stand, keep, the site."""
    return id(m.lm), str(m.device), sum(p._version for p in m.lm.parameters()), hash(tuple(map(tuple, keep_ids))), name


def _gram_add(G, k, w=1.0):
    """G += k^T diag(w) k on and above G's diagonal blocks of _GRAM_BLOCK inputs, about half the products of the full
    k^T k; _gram_fill completes it. w: one number, or a weight per row as a column."""
    kw, alpha = (k * w, 1.0) if hasattr(w, 'shape') else (k, float(w))
    for a in range(0, k.shape[1], _GRAM_BLOCK):
        G[a:a + _GRAM_BLOCK, a:].addmm_(kw[:, a:a + _GRAM_BLOCK].T, k[:, a:], alpha=alpha)


def _gram_fill(G):
    """The blocks below the diagonal from those above it, after _gram_add."""
    for a in range(_GRAM_BLOCK, G.shape[0], _GRAM_BLOCK):
        G[a:a + _GRAM_BLOCK, :a] = G[:a, a:a + _GRAM_BLOCK].T
    return G


def _site_grams(m, keep_ids, sites, keys, batch):
    """keep's Gram at each site's input as m reads keep, from one read, into m's cache."""
    if not sites:
        return
    T, net = m.T, dict(m.lm.named_modules())
    G = {}
    for _, _, name, mod in sites:
        d_in = mod.weight.shape[0] if type(mod).__name__ == 'Conv1D' else mod.weight.shape[1]
        G[name] = T.zeros(d_in, d_in, dtype=T.float64, device=m.device)
    grab = [(net[name], 'in') for _, _, name, _ in sites]
    for s0 in range(0, len(keep_ids), batch):
        rows = keep_ids[s0:s0 + batch]
        got = m._read(rows, [1] * len(rows), grab, net[sites[-1][1]])
        for j, (_, _, name, _) in enumerate(sites):
            _gram_add(G[name], T.cat([r[j] for r in got]).double())
    grams = m.__dict__.setdefault('_keep_grams', {})
    for name in G:
        grams[keys[name]] = _gram_fill(G[name])


def _goals(m, ids, segs, points):
    """What each point, (module, 'out') or (module, 'in'), sees at every position of each segment read after ids, on
    the CPU. ids are read once and their cache reused."""
    T, seen, net = m.T, {}, m.lm.base_model

    def grab(j, where):
        if where == 'in':
            return lambda mod, args: seen.__setitem__(j, args[0])
        return lambda mod, args, out: seen.__setitem__(j, out[0] if isinstance(out, tuple) else out)
    hooks = [mod.register_forward_pre_hook(grab(j, w)) if w == 'in' else mod.register_forward_hook(grab(j, w))
             for j, (mod, w) in enumerate(points)]
    out = []
    try:
        with T.no_grad():
            cache = net(input_ids=T.tensor([ids[:-1]], device=m.device), use_cache=True).past_key_values \
                if len(ids) > 1 else None
            for seg in segs:
                net(input_ids=T.tensor([ids[-1:] + seg], device=m.device), past_key_values=cache, use_cache=True)
                out.append([seen[j][0, 1:].cpu() for j in range(len(points))])
                if cache is not None:
                    _trim(cache, len(ids) - 1)
    finally:
        for h in hooks:
            h.remove()
    return out


def _start(m, rows, starts, layers, first, last, outs=()):
    """Rows read by m as _read reads them, up to block last of layers. Returns the stream entering block first, each
    block's other arguments from first to last as (args, kwargs, by name), which positions count (start: onwards, per
    row, on the device), and each listed layer's block output at those positions, rows joined; the rest on the CPU."""
    T, calls, seen = m.T, {}, {}
    ids = T.full((len(rows), max(map(len, rows))), m.sep, dtype=T.long, device=m.device)
    mask = T.zeros_like(ids)
    for r, x in enumerate(rows):
        ids[r, :len(x)] = T.tensor(x, device=m.device)
        mask[r, :len(x)] = 1
    valid = (T.arange(ids.shape[1], device=m.device) >= T.tensor(starts, device=m.device)[:, None]) & (mask > 0)

    def grab(li):
        def hook(mod, args, kwargs):
            by_name = not args
            rest = {k: v for k, v in kwargs.items() if k != 'hidden_states'}
            calls[li] = (args if by_name else args[1:], rest, by_name)
            if li == first:
                seen['h'] = (kwargs['hidden_states'] if by_name else args[0]).clone()
        return hook

    def take(i):
        def hook(mod, args, out):
            seen[i] = (out[0] if isinstance(out, tuple) else out)[valid]
        return hook

    def halt(mod, args, out):
        raise _Stop
    handles = []
    try:
        handles = [layers[li].register_forward_pre_hook(grab(li), with_kwargs=True) for li in range(first, last + 1)]
        handles += [layers[li].register_forward_hook(take(i)) for i, li in enumerate(outs)]
        handles.append(layers[last].register_forward_hook(halt))
        with T.no_grad():
            m.lm.base_model(input_ids=ids, attention_mask=mask, use_cache=False)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return seen['h'], calls, valid, [seen[i] for i in range(len(outs))]


def _move(T, x, device, memo=None):
    """The tensors in nested tuples, lists and dicts on device, a tensor shared within x moved once."""
    memo = {} if memo is None else memo
    if isinstance(x, T.Tensor):
        if id(x) not in memo:
            memo[id(x)] = x.to(device)
        return memo[id(x)]
    if isinstance(x, (tuple, list)):
        return type(x)(_move(T, v, device, memo) for v in x)
    if isinstance(x, dict):
        return {k: _move(T, v, device, memo) for k, v in x.items()}
    return x


def _apply(block, h, call):
    """A block applied to the residual stream h with the other arguments the model gave it for this batch."""
    args, kwargs, by_name = call
    out = block(*args, hidden_states=h, **kwargs) if by_name else block(h, *args, **kwargs)
    return out[0] if isinstance(out, tuple) else out


_RHS_CHUNK, _RHS_TOP = 2048, 16


def _rhs_add(B, d, kv, exact=False):
    """exact (ridge < 1e-2): main's fp64 B.addmm_, so bitsy's default ridge keeps main's math. Otherwise:
    B += d^T kv as fp32 GEMMs over row chunks summed in fp64, with kv's top-|k| input channels kept in fp64
    (the Gram's tile2048 top16 rule applied to the right-hand side). d: rows x d_out fp64, kv: rows x d_in fp64."""
    if exact:
        B.addmm_(d.T, kv)
        return
    top = kv.abs().amax(0).topk(min(_RHS_TOP, kv.shape[1])).indices if _RHS_TOP else None
    k32, d32 = kv.float(), d.float()
    if top is not None:
        k32[:, top] = 0
    for s in range(0, kv.shape[0], _RHS_CHUNK):
        B.add_((d32[s:s + _RHS_CHUNK].T @ k32[s:s + _RHS_CHUNK]).double())
    if top is not None:
        B[:, top] += d.T @ kv[:, top]


def fold(c, keep=True):
    """Fold c's hooked changes into its projection weights (W0 + dW) and remove the hooks; c.written is kept. With keep,
    the first fold of each projection keeps its W0 (c._W0) and the summed dW (c._dW_total), so restore(c) returns to
    base."""
    mods = dict(c.lm.named_modules())
    if c.__dict__.get('_changes'):
        c.__dict__.pop('_keep_grams', None)  # cached on the old weights
    with c.T.no_grad():
        for name, dW in c._changes.items():
            W = mods[name].weight
            if keep:
                c.__dict__.setdefault('_W0', {}).setdefault(name, W.detach().clone())
                tot = c.__dict__.setdefault('_dW_total', {})
                tot[name] = tot[name] + dW if name in tot else dW.clone()
            W.add_((dW.T if type(mods[name]).__name__ == 'Conv1D' else dW).to(W.device, W.dtype))
    for h in c._hooks.values():
        h.remove()
    c._changes, c._hooks = {}, {}
    return c


def restore(c):
    """Undo every copy=False write on c: remove its hooks and copy back each folded projection's kept W0 (exact
    base)."""
    for h in c.__dict__.get('_hooks', {}).values():
        h.remove()
    mods = dict(c.lm.named_modules())
    with c.T.no_grad():
        for name, W0 in c.__dict__.pop('_W0', {}).items():
            mods[name].weight.copy_(W0)
    for k in ('_keep_grams', '_dW_total'):
        c.__dict__.pop(k, None)
    c._changes, c._hooks = {}, {}
    return c
