"""Trainer tissue bookkeeping must not call .item() inside the batch loop."""

from __future__ import annotations

import ast
from pathlib import Path


def test_train_epoch_defers_tissue_host_sync():
    src = Path("src/synthrad_sct/training/trainer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    train_epoch = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_train_epoch":
            train_epoch = node
            break
    assert train_epoch is not None

    # Find the for-batch loop; .item() must not appear inside it.
    batch_loop = None
    for stmt in train_epoch.body:
        if isinstance(stmt, ast.For):
            batch_loop = stmt
            break
    assert batch_loop is not None

    item_calls = []
    for n in ast.walk(batch_loop):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "item":
            item_calls.append(n.lineno)
    assert item_calls == [], f".item() inside batch loop at lines {item_calls}"
