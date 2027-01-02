"""同じ時刻どうしの似かた（genten_same_room・genten_read_same が使う）"""
import numpy as np


def like(a, b, skip=6):
    """同じ時刻どうしの似かた − ほかの時刻（2.3秒より離れた物）との似かた。窓ごとに返す"""
    Z = []; skip = min(skip, len(a) // 4)
    for X in (a, b): X = np.sqrt(X[skip:].astype(np.float32)); X = X - X.mean(0); Z.append(X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9))
    C = Z[0] @ Z[1].T; n = len(C); far = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) >= 3; o = np.where(far, C, 0); return np.diag(C) - (o.sum(0) + o.sum(1)) / (2 * far.sum(1))
