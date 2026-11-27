"""固定种子的小 MLP 训练 demo (纯 numpy), 用于验证检查点重切。

模型 (维度刻意选成不能被 8 整除, 覆盖不等块)::

    x(13) -> W1(13x10) -> relu -> W2(10x7) -> softmax 交叉熵

优化器: 带动量的 SGD (momentum=0.9)。每张可训练张量都有同形状的动量状态,
动量随参数一起进检查点、一起重切。

训练以"数据并行 + ZeRO 风格参数分片"的方式用多进程模拟:

- 每个进程只拥有参数/动量的一个分片 (或完整副本);
- 每步通过一个共享的 manager dict 做 all-gather, 拼出完整参数后,
  各进程在完全相同的 batch 上做完全相同的前向/反向;
- 每个进程只更新自己拥有的那部分元素。因为 batch、初始化、超参全部一致,
  梯度逐元素相同, 所以无论用多少个进程, 数学上都与单进程参考训练逐位相同。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# (名字, 全局形状, 默认切分轴)。13/10/7 都不能被 8 整除。
PARAM_SPECS = [
    ("W1", (13, 10), 0),
    ("b1", (10,), None),
    ("W2", (10, 7), 1),
    ("b2", (7,), None),
]
PARAM_NAMES = [name for name, _, _ in PARAM_SPECS]
MOMENTUM_PREFIX = "m_"
SEED_INIT = 20261128
SEED_DATA = 424242
MOMENTUM = 0.9
LR = 0.05
BATCH_SIZE = 16
N_STEPS = 24
CHECKPOINT_STEP = 10  # 训到一半存检查点 (已完成 10 步时)


def initial_parameters(seed: int = SEED_INIT) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    params = {}
    for name, shape, _ in PARAM_SPECS:
        # He 初始化, 固定种子 => 任何进程布局下初始权重逐位相同
        scale = np.sqrt(2.0 / shape[0])
        params[name] = (rng.standard_normal(shape) * scale).astype(np.float64)
    return params


def make_dataset(n: int = 256, seed: int = SEED_DATA) -> tuple[np.ndarray, np.ndarray]:
    """固定随机数据集: 一个随机教师网络产生标签, 保证各进程拿到同样的数据。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 13))
    teacher = rng.standard_normal((13, 7))
    logits = X @ teacher
    y = np.argmax(logits, axis=1).astype(np.int64)
    return X, y


def batch_at_step(step: int, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每一步的 batch 由步号确定性决定, 恢复训练后能精确续上。"""
    rng = np.random.default_rng(1000 + step)
    idx = rng.integers(0, X.shape[0], size=BATCH_SIZE)
    return X[idx], y[idx]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward_backward(params: dict[str, np.ndarray], X: np.ndarray, y: np.ndarray):
    """前向 + 反向, 返回 (loss, grads)。所有运算顺序固定, 结果确定。"""
    h_pre = X @ params["W1"] + params["b1"]
    h = np.maximum(h_pre, 0.0)
    logits = h @ params["W2"] + params["b2"]
    probs = softmax(logits)
    loss = -np.log(probs[np.arange(len(y)), y]).mean()

    dlogits = probs.copy()
    dlogits[np.arange(len(y)), y] -= 1.0
    dlogits /= len(y)
    grads = {
        "W2": h.T @ dlogits,
        "b2": dlogits.sum(axis=0),
    }
    dh = dlogits @ params["W2"].T
    dh_pre = dh * (h_pre > 0)
    grads["W1"] = X.T @ dh_pre
    grads["b1"] = dh_pre.sum(axis=0)
    return loss, grads


def sgd_momentum_step(
    params: dict[str, np.ndarray],
    momentum: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
) -> None:
    """原地更新: m = βm + g; θ -= lr·m。"""
    for name in PARAM_NAMES:
        momentum[name] *= MOMENTUM
        momentum[name] += grads[name]
        params[name] -= LR * momentum[name]


# ---------------------------------------------------------------- 单进程参考

def reference_train(
    start_step: int = 0,
    init_params: dict[str, np.ndarray] | None = None,
    init_momentum: dict[str, np.ndarray] | None = None,
    n_steps: int = N_STEPS,
):
    """单进程全量训练, 返回每一步的 (step, loss, params, momentum) 快照。"""
    params = initial_parameters() if init_params is None else {
        k: v.copy() for k, v in init_params.items()
    }
    if init_momentum is None:
        momentum = {k: np.zeros_like(v) for k, v in params.items()}
    else:
        momentum = {k: v.copy() for k, v in init_momentum.items()}
    X, y = make_dataset()
    snapshots = []
    for step in range(start_step, n_steps):
        xb, yb = batch_at_step(step, X, y)
        loss, grads = forward_backward(params, xb, yb)
        sgd_momentum_step(params, momentum, grads)
        snapshots.append((
            step + 1,
            loss,
            {k: v.copy() for k, v in params.items()},
            {MOMENTUM_PREFIX + k: v.copy() for k, v in momentum.items()},
        ))
    return snapshots


# ------------------------------------------------------------ 分片布局辅助

def make_layout(world_size: int, row_axes: dict[str, int] | None = None) -> dict[str, int | None]:
    """返回 name -> 切分轴 的布局表; 默认用 PARAM_SPECS 里的轴。"""
    layout = {}
    for name, _, default_axis in PARAM_SPECS:
        layout[name] = default_axis if row_axes is None else row_axes.get(name, default_axis)
    # 动量轴与对应参数完全一致
    for name in PARAM_NAMES:
        layout[MOMENTUM_PREFIX + name] = layout[name]
    return layout


def shard_for_rank(full: dict[str, np.ndarray], layout: dict[str, int | None],
                   rank: int, world_size: int):
    """把完整张量字典按布局切出某 rank 的本地分片 (训练启动/校验用)。"""
    from .spec import Spec

    local, specs = {}, {}
    for name, arr in full.items():
        axis = layout[name]
        spec = Spec(axis=axis, rank=rank, world_size=world_size)
        sl = [slice(None)] * arr.ndim
        if axis is not None:
            start, stop = spec.range_on(arr.shape[axis])
            sl[axis] = slice(start, stop)
        local[name] = arr[tuple(sl)].copy()
        specs[name] = spec
    return local, specs


def assemble_full(local_shards: list[dict[str, np.ndarray]],
                  layout: dict[str, int | None],
                  global_shapes: dict[str, tuple[int, ...]]) -> dict[str, np.ndarray]:
    """把各进程的本地分片拼回完整张量 (all-gather 的本地等价实现)。"""
    world_size = len(local_shards)
    full = {}
    for name, shape in global_shapes.items():
        arr = np.empty(shape, dtype=local_shards[0][name].dtype)
        axis = layout[name]
        for rank in range(world_size):
            from .spec import axis_range
            sl = [slice(None)] * len(shape)
            if axis is not None:
                start, stop = axis_range(shape[axis], world_size, rank)
                sl[axis] = slice(start, stop)
            else:
                # 复制张量: 各进程内容应一致, 取 rank 0 的即可
                if rank == 0:
                    arr[:] = local_shards[0][name]
                continue
            arr[tuple(sl)] = local_shards[rank][name]
        full[name] = arr
    return full


@dataclass
class WorkerResult:
    rank: int
    losses: list
    bytes_read: int
    reads_by_file: dict
    plan: dict
    error: str | None = None
