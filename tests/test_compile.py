"""compile() on GPT-2: the caller's model is unchanged, the copy carries no hooks, and the written copy answers."""
import numpy as np
import pytest
import torch

from bitsy import bakeoff
from bitsy.models import Local

DOC = 'The capital of the island of Veloria is Marn, founded in 1412 by the sailor Edda Kvist.'
TRAIN = [('Q: What is the capital of Veloria? A:', ' Marn'), ('Q: Who founded Marn? A:', ' Edda Kvist'),
         ('Q: When was Marn founded? A:', ' 1412')]
KEEP = ['The weather in Paris is mild in spring.', 'Water boils at one hundred degrees Celsius at sea level.',
        'The cat sat on the mat and looked at the door.', 'Mathematics studies numbers, shapes and patterns.'] * 8


def test_copy_leaves_caller_unchanged():
    m = Local('gpt2')
    base = bakeoff.score(m, [], TRAIN)['cost']
    for ep in (1, 2):
        c = m.compile([(DOC, TRAIN)], KEEP, epochs=ep, only=m.block('mlp', range(6, 12)))
        assert not any(mod._forward_hooks for mod in c.lm.modules())
        assert np.array_equal(bakeoff.score(m, [], TRAIN)['cost'], base)
        assert (bakeoff.score(c, [], TRAIN)['cost'] < base).all()


def test_copy_false_then_copy_and_twice():
    from bitsy.c2w import fold
    def nh(x):
        return sum(len(mod._forward_hooks) for mod in x.lm.modules())
    m = Local('gpt2')
    m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', range(6, 12)), copy=False)
    c = m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', range(6, 12)))
    assert nh(c) == 0
    cost = bakeoff.score(c, [], TRAIN)['cost']
    for k in m._changes:
        m._changes[k].mul_(0)
    assert np.array_equal(bakeoff.score(c, [], TRAIN)['cost'], cost)
    m2 = Local('gpt2')
    for _ in range(2):
        m2.compile([(DOC, TRAIN)], KEEP, only=m2.block('mlp', range(6, 12)), copy=False)
    assert nh(m2) == 6
    fold(m2)
    assert nh(m2) == 0


def test_restore_after_two_copy_false_writes_is_base():
    from bitsy.c2w import restore
    m = Local('gpt2')
    base = bakeoff.score(m, [], TRAIN)['cost']
    W0 = {n: p.detach().clone() for n, p in m.lm.named_parameters()}
    for _ in range(2):
        m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', range(6, 12)), copy=False)
    assert len(m._dW_total) == 6
    assert not np.array_equal(bakeoff.score(m, [], TRAIN)['cost'], base)
    restore(m)
    assert sum(len(mod._forward_hooks) for mod in m.lm.modules()) == 0
    assert all(torch.equal(p, W0[n]) for n, p in m.lm.named_parameters())
    assert np.array_equal(bakeoff.score(m, [], TRAIN)['cost'], base)


def test_second_write_after_hooked_equals_write_on_folded():
    from bitsy.c2w import fold
    def only(x):
        return x.block('mlp', range(6, 12))
    a, b = Local('gpt2'), Local('gpt2')
    for x in (a, b):
        x.compile([(DOC, TRAIN)], KEEP, only=only(x), copy=False)
    fold(b)
    for x in (a, b):
        x.compile([(DOC, TRAIN)], KEEP, only=only(x), copy=False)
    assert all(torch.equal(a._changes[k], b._changes[k]) for k in a._changes)
    assert np.array_equal(bakeoff.score(a, [], TRAIN)['cost'], bakeoff.score(b, [], TRAIN)['cost'])


def test_copy_after_fold_keeps_restore_record_separate():
    from bitsy.c2w import fold, restore
    m = Local('gpt2')
    W0 = {n: p.detach().clone() for n, p in m.lm.named_parameters()}
    m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', range(6, 9)), copy=False)
    fold(m)
    tot = {k: v.clone() for k, v in m._dW_total.items()}
    c = m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', range(6, 12)))
    assert '_W0' not in c.__dict__ and '_dW_total' not in c.__dict__
    c.compile([(DOC, TRAIN)], KEEP, only=c.block('mlp', range(6, 12)), copy=False)
    fold(c)
    assert c._W0 is not m._W0 and c._dW_total is not m._dW_total
    assert sorted(m._W0) == sorted(tot)
    assert all(torch.equal(m._dW_total[k], tot[k]) for k in tot)
    restore(m)
    assert all(torch.equal(p, W0[n]) for n, p in m.lm.named_parameters())


def _main_local(path):
    import importlib
    import importlib.util
    import os
    import sys
    spec = importlib.util.spec_from_file_location('bitsy_main', os.path.join(path, '__init__.py'),
                                                  submodule_search_locations=[path])
    mod = importlib.util.module_from_spec(spec)
    sys.modules['bitsy_main'] = mod
    spec.loader.exec_module(mod)
    return importlib.import_module('bitsy_main.models').Local


def _main_dir(tmp_path):
    """main's bitsy/: BITSY_MAIN if set, else `git archive 3188933 bitsy` from this repo's history."""
    import os
    import subprocess
    if os.environ.get('BITSY_MAIN'):
        return os.environ['BITSY_MAIN']
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        tar = subprocess.run(['git', '-C', root, 'archive', '3188933', 'bitsy'], check=True, capture_output=True).stdout
        subprocess.run(['tar', '-x', '-C', str(tmp_path)], input=tar, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('no git history with 3188933 and BITSY_MAIN unset')
    return os.path.join(str(tmp_path), 'bitsy')


@pytest.mark.parametrize('epochs,rank,sites,ridge', [(1, None, range(6, 12), 1e-4), (2, None, range(6, 12), 1e-4),
                                                    (1, 8, range(6, 9), 1e-4), (1, None, range(6, 9), 1e-2)])
def test_new_body_matches_main_body(tmp_path, epochs, rank, sites, ridge):
    """Spec (a): per-site dW and bits of the new compile against main 3188933's, on its epochs, rank and
    ridge >= 1e-2 paths."""
    kw = dict(epochs=epochs, rank=rank, ridge=ridge)
    m = Local('gpt2')
    W = {k: p.detach().double().clone() for k, p in m.lm.named_parameters()}
    c = m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', sites), **kw)
    mm = _main_local(_main_dir(tmp_path))('gpt2')
    cm = mm.compile([(DOC, TRAIN)], KEEP, only=mm.block('mlp', sites), **kw)
    new = dict(c.lm.named_parameters())
    worst = 0.0
    for k, p in cm.lm.named_parameters():
        dm = p.detach().double() - W[k]
        if dm.abs().max() == 0:
            assert torch.equal(new[k].detach().double(), W[k]), k
            continue
        dn = new[k].detach().double() - W[k]
        rel = ((dn.norm() - dm.norm()).abs() / dm.norm()).item()  # per-site |dW|/|W| gap, |W| cancels
        cos = (dn.flatten() @ dm.flatten() / (dn.norm() * dm.norm())).item()
        print('SITE', k, 'dW_new/W', (dn.norm() / W[k].norm()).item(), 'dW_main/W', (dm.norm() / W[k].norm()).item(),
              'rel', rel, 'cos', cos)
        cb = 1e-9 if ridge < 1e-2 else 1e-5  # ridge >= 1e-2 solves in fp32: 1 - cos 1.4e-6 there, 1.6e-10 below
        worst = max(worst, rel / 1e-5, (1 - cos) / cb)  # bounds ~5x over measured 2.2e-6 / 1.6e-10
    bn, bm = bakeoff.score(c, [], TRAIN)['cost'], bakeoff.score(cm, [], TRAIN)['cost']
    print('BITS new', list(bn), 'main', list(bm), 'worst/bound', worst)
    assert worst < 1
    assert np.allclose(bn, bm, rtol=1e-3)


def test_cholesky_fallback_logs_each_site_and_solves(monkeypatch, caplog):
    """The F32 cholesky_ex fallback (ridge >= 1e-2) logs once per site and still solves in fp64 under -W error."""
    import logging
    import warnings

    import torch as T
    real = T.linalg.cholesky_ex

    def forced(A, **kw):
        L, info = real(A, **kw)
        return L, T.ones_like(info) * 3

    monkeypatch.setattr(T.linalg, 'cholesky_ex', forced)
    m = Local('gpt2')
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING, logger='bitsy.c2w'):
        warnings.simplefilter('error', RuntimeWarning)
        m.compile([(DOC, TRAIN)], KEEP, only=m.block('mlp', range(6, 9)), ridge=1e-2)
    assert sum('fp64 fallback' in r.getMessage() for r in caplog.records) == 3
