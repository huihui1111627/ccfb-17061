"""多进程训练运行器: 用 multiprocessing 模拟多机训练进程。

每个 worker 进程:
1. 按自己的 rank 切出参数/动量分片 (或从检查点按区域加载);
2. 每步通过 manager dict 交换分片, 在 barrier 处汇合后 all-gather 出完整参数;
3. 在相同 batch 上做相同的前向反向, 只更新自己拥有的元素;
4. 到检查点步时各自只写自己的分片文件。

同步方式: 每个同步点使用一个*独立*的 ``manager.Barrier`` 实例, 每个实例
全程只 wait 一次。复用同一个 Barrier 跨多个同步点时, 其内部代际计数会在
快进程提前进入下一轮时错位导致死锁; 独立实例没有这个问题。
"""

from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from .load import CountingReader, build_load_plan, execute_plan
from .manifest import read_manifest, manifest_path
from .save import CheckpointWriter, finalize_checkpoint
from .spec import Spec
from .training import (
    MOMENTUM_PREFIX,
    N_STEPS,
    PARAM_NAMES,
    PARAM_SPECS,
    WorkerResult,
    assemble_full,
    batch_at_step,
    forward_backward,
    initial_parameters,
    make_dataset,
    shard_for_rank,
)


def _worker(rank, world_size, layout_axes, ckpt_dir, save_step, total_steps,
            exchange, gather_barriers, update_barriers,
            sidecar_barrier, manifest_done, return_q, only_load):
    try:
        layout = dict(layout_axes)
        global_shapes = {name: tuple(shape) for name, shape, _ in PARAM_SPECS}
        for name in PARAM_NAMES:
            global_shapes[MOMENTUM_PREFIX + name] = global_shapes[name]
        all_names = list(global_shapes.keys())
        losses = []
        reader = CountingReader(ckpt_dir) if ckpt_dir else None
        plan = None

        if ckpt_dir and os.path.exists(manifest_path(ckpt_dir)):
            # ---------- 从检查点恢复: 按区域只读自己需要的部分 ----------
            manifest = read_manifest(manifest_path(ckpt_dir))
            specs = {
                name: Spec(axis=layout[name], rank=rank, world_size=world_size)
                for name in all_names
                if only_load is None or name in only_load
            }
            plan = build_load_plan(
                manifest, specs, rank, world_size, ckpt_dir, only=only_load
            )
            local = execute_plan(plan, reader=reader)
            start_step = int(manifest.training_state["step"])
            if only_load is not None:
                # 只加载模式 (例如推理只要参数): 不训练、不存检查点,
                # 直接回传读取方案与字节计数供核对
                return_q.put(WorkerResult(
                    rank=rank, losses=[],
                    bytes_read=reader.bytes_read if reader else 0,
                    reads_by_file=dict(reader.reads_by_file) if reader else {},
                    plan=plan.to_dict(),
                ))
                if reader:
                    reader.close()
                return
        else:
            # ---------- 从头训练: 固定种子初始化后按 rank 切 ----------
            full_params = initial_parameters()
            full_mom = {MOMENTUM_PREFIX + k: np.zeros_like(v)
                        for k, v in full_params.items()}
            full = {**full_params, **full_mom}
            local, _ = shard_for_rank(full, layout, rank, world_size)
            start_step = 0

        specs_local = {
            name: Spec(axis=layout[name], rank=rank, world_size=world_size)
            for name in all_names
        }
        X, y = make_dataset()

        for step in range(start_step, total_steps):
            xb, yb = batch_at_step(step, X, y)

            # ---- 会合点 1: 交出本 rank 的参数分片, 汇合后 all-gather ----
            exchange[f"gather:step{step}:rank{rank}"] = {
                n: local[n].copy() for n in PARAM_NAMES
            }
            gather_barriers[step].wait()
            param_shards = [
                exchange[f"gather:step{step}:rank{r}"] for r in range(world_size)
            ]
            full_params = assemble_full(
                param_shards,
                {n: layout[n] for n in PARAM_NAMES},
                {n: global_shapes[n] for n in PARAM_NAMES},
            )
            loss, grads = forward_backward(full_params, xb, yb)
            losses.append((step + 1, float(loss)))

            # 只更新本 rank 拥有的元素 (先算到临时变量再整块写回;
            # 复制张量每个 rank 都算同样的更新, 结果一致)。
            # 注意: grads 是全局张量, 用全局坐标切; local 是本进程的小数组,
            # 必须把全局区间换算成本地相对区间, 否则不能整除时会切出空数组。
            for name in PARAM_NAMES:
                axis = layout[name]
                g = grads[name]
                local_sl = [slice(None)] * g.ndim
                grad_sl = [slice(None)] * g.ndim
                if axis is not None:
                    gstart, gstop = specs_local[name].range_on(g.shape[axis])
                    length = gstop - gstart
                    grad_sl[axis] = slice(gstart, gstop)
                    local_sl[axis] = slice(0, length)
                local_sl = tuple(local_sl)
                grad_sl = tuple(grad_sl)
                mname = MOMENTUM_PREFIX + name
                new_m = local[mname][local_sl] * 0.9 + g[grad_sl]
                local[mname][local_sl] = new_m
                local[name][local_sl] = local[name][local_sl] - 0.05 * new_m

            # ---- 会合点 2: 所有 rank 完成本步更新后再进入下一步 ----
            update_barriers[step].wait()

        # ---------- 存检查点: 每个进程只写自己那份 ----------
        if save_step is not None:
            # 先各自写分片与 sidecar (不涉及互相等待)
            writer = CheckpointWriter(ckpt_dir, rank, world_size, barrier=None)
            for name in all_names:
                writer.add_tensor(
                    name, local[name], specs_local[name], global_shapes[name]
                )
            writer.close(training_state={"step": int(save_step)})
            # 会合点 3: 等所有 sidecar 落盘, rank 0 汇总 manifest 后通知大家
            sidecar_barrier.wait()
            if rank == 0:
                finalize_checkpoint(ckpt_dir, world_size)
                manifest_done.set()
            else:
                manifest_done.wait()

        return_q.put(WorkerResult(
            rank=rank,
            losses=losses,
            bytes_read=reader.bytes_read if reader else 0,
            reads_by_file=dict(reader.reads_by_file) if reader else {},
            plan=plan.to_dict() if plan is not None else {},
        ))
        if reader:
            reader.close()
    except Exception as exc:  # 让主进程能看到真正的报错
        import traceback
        return_q.put(WorkerResult(
            rank=rank, losses=[], bytes_read=0, reads_by_file={},
            plan={}, error=f"{exc!r}\n{traceback.format_exc()}",
        ))


def run_distributed(world_size: int, layout_axes: dict[str, int | None],
                    ckpt_dir: str | None = None, save_step: int | None = None,
                    total_steps: int = N_STEPS, only_load: set[str] | None = None,
                    start_method: str = "spawn") -> list[WorkerResult]:
    """启动 world_size 个进程跑训练, 返回每个 worker 的结果。"""
    ctx = mp.get_context(start_method)
    manager = ctx.Manager()
    exchange = manager.dict()
    # 每个同步点一个独立 barrier, 全程只 wait 一次, 避免代际错位死锁
    gather_barriers = [manager.Barrier(world_size) for _ in range(total_steps)]
    update_barriers = [manager.Barrier(world_size) for _ in range(total_steps)]
    sidecar_barrier = manager.Barrier(world_size)
    manifest_done = manager.Event()
    return_q = manager.Queue()
    procs = []
    for rank in range(world_size):
        p = ctx.Process(
            target=_worker,
            args=(rank, world_size, layout_axes, ckpt_dir, save_step,
                  total_steps, exchange, gather_barriers, update_barriers,
                  sidecar_barrier, manifest_done, return_q, only_load),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join(timeout=300)
        if p.is_alive():
            p.terminate()
            raise TimeoutError(f"worker {p.pid} 超时未结束")
        if p.exitcode != 0:
            raise RuntimeError(f"worker 退出码 {p.exitcode} (rank 见队列消息)")
    results = []
    while not return_q.empty():
        results.append(return_q.get())
    manager.shutdown()
    results.sort(key=lambda r: r.rank)
    for r in results:
        if r.error:
            raise RuntimeError(f"rank {r.rank} 报错:\n{r.error}")
    if len(results) != world_size:
        raise RuntimeError(f"只收到 {len(results)}/{world_size} 个 worker 结果")
    return results
