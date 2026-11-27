"""检查点保存: 每个进程只写自己那一份分片。

用法 (每个训练进程各自执行)::

    writer = CheckpointWriter(ckpt_dir, rank=rank, world_size=8, barrier=barrier)
    writer.add_tensor("W1", local_W1, spec=Spec.row(rank, 8), global_shape=(64, 32))
    writer.add_tensor("b1", local_b1, spec=Spec.replicated(rank, 8), global_shape=(32,))
    writer.close(training_state={"step": step})

每个进程只会创建/写自己的 ``shard-rankXXXXX.npyraw`` 和一个临时 sidecar,
不会碰其他进程的文件; 最后的 ``manifest.json`` 由 rank 0 汇总所有 sidecar
原子写出。barrier 为 None 时退化为单进程模式。
"""

from __future__ import annotations

import json
import os
from typing import Callable, Mapping

import numpy as np

from .manifest import (
    Chunk,
    Manifest,
    TensorMeta,
    manifest_path,
    shard_filename,
    write_manifest,
)
from .spec import Spec


class CheckpointWriter:
    def __init__(
        self,
        ckpt_dir: str,
        rank: int,
        world_size: int,
        barrier: Callable[[], None] | None = None,
    ):
        if not (0 <= rank < world_size):
            raise ValueError(f"rank={rank} 超出 world_size={world_size}")
        os.makedirs(ckpt_dir, exist_ok=True)
        self.ckpt_dir = ckpt_dir
        self.rank = rank
        self.world_size = world_size
        self._barrier = barrier
        self._file = open(os.path.join(ckpt_dir, shard_filename(rank)), "wb")
        self._offset = 0
        # name -> (global_shape, dtype, axis, chunk)
        self._entries: dict[str, tuple] = {}
        self._closed = False

    def add_tensor(
        self,
        name: str,
        local_array: np.ndarray,
        spec: Spec,
        global_shape: tuple[int, ...],
    ) -> Chunk:
        """追加写出一张张量的本地分片。

        global_shape 是该张量在逻辑上的完整形状; local_array 必须与
        ``spec.local_shape_for(global_shape)`` 完全一致。
        """
        if self._closed:
            raise RuntimeError("writer 已经关闭")
        if name in self._entries:
            raise ValueError(f"张量 {name!r} 被重复写入")
        if spec.rank != self.rank or spec.world_size != self.world_size:
            raise ValueError("spec 的 rank/world_size 与 writer 不一致")
        global_shape = tuple(int(x) for x in global_shape)
        expected = spec.local_shape_for(global_shape)
        if tuple(local_array.shape) != expected:
            raise ValueError(
                f"张量 {name!r} 本地形状 {tuple(local_array.shape)} 与切分规则"
                f"预期的 {expected} 不符 (global_shape={global_shape}, spec={spec})"
            )
        arr = np.ascontiguousarray(local_array)
        offset = self._offset
        self._file.write(arr.tobytes(order="C"))
        nbytes = arr.nbytes
        self._offset += nbytes

        # 该块在全局张量上覆盖的区间。复制时每个维度都是整段。
        gs = [slice(0, d) for d in global_shape]
        if spec.axis is not None:
            start, stop = spec.range_on(global_shape[spec.axis])
            gs[spec.axis] = slice(start, stop)
        chunk = Chunk(
            tensor_name=name,
            source_rank=self.rank,
            axis=spec.axis,
            global_slice=tuple(gs),
            shape=tuple(arr.shape),
            file=shard_filename(self.rank),
            offset=offset,
            nbytes=nbytes,
        )
        self._entries[name] = (global_shape, str(arr.dtype), spec.axis, chunk)
        return chunk

    def _write_sidecar(self, training_state: dict) -> str:
        payload = {
            "rank": self.rank,
            "world_size": self.world_size,
            "training_state": training_state,
            "tensors": {
                name: {
                    "shape": list(global_shape),
                    "dtype": dtype,
                    "axis": axis,
                    "chunk": chunk.to_dict(),
                }
                for name, (global_shape, dtype, axis, chunk) in self._entries.items()
            },
        }
        path = os.path.join(self.ckpt_dir, f".sidecar-rank{self.rank:05d}.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True)
        os.replace(tmp, path)
        return path

    def _merge_sidecars(self) -> Manifest:
        """rank 0 汇总所有进程的 sidecar, 生成唯一的 manifest.json。

        调用前所有 sidecar 必须已经落盘 (barrier 汇合, 或单进程顺序写完)。
        """
        paths = [
            os.path.join(self.ckpt_dir, f".sidecar-rank{r:05d}.json")
            for r in range(self.world_size)
        ]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"还缺少其他进程的 sidecar: {missing}")
        metas: dict[str, TensorMeta] = {}
        training_state: dict = {}
        seen_world_sizes = set()
        for r in range(self.world_size):
            with open(paths[r], "r", encoding="utf-8") as f:
                payload = json.load(f)
            seen_world_sizes.add(int(payload["world_size"]))
            if r == 0:
                training_state = payload.get("training_state", {})
            for name, ent in payload["tensors"].items():
                chunk = Chunk.from_dict(ent["chunk"])
                shape = tuple(int(x) for x in ent["shape"])
                axis = ent["axis"]
                if name not in metas:
                    metas[name] = TensorMeta(
                        name=name, shape=shape, dtype=ent["dtype"], axis=axis
                    )
                meta = metas[name]
                if meta.shape != shape or meta.dtype != ent["dtype"] or meta.axis != axis:
                    raise ValueError(
                        f"张量 {name!r} 在不同进程的元信息不一致: "
                        f"{(meta.shape, meta.dtype, meta.axis)} vs {(shape, ent['dtype'], axis)}"
                    )
                meta.chunks.append(chunk)
        if seen_world_sizes != {self.world_size}:
            raise ValueError(f"sidecar 中的 world_size 不一致: {seen_world_sizes}")
        for name, meta in metas.items():
            if len(meta.chunks) != self.world_size:
                raise ValueError(
                    f"张量 {name!r} 只有 {len(meta.chunks)} 个分片, "
                    f"预期 {self.world_size} 个"
                )
            meta.chunks.sort(key=lambda c: c.source_rank)
            self._validate_coverage(meta)
        return Manifest(
            save_world_size=self.world_size,
            tensors=metas,
            training_state=training_state,
        )

    @staticmethod
    def _validate_coverage(meta: TensorMeta) -> None:
        """检查分片覆盖关系。

        - 切分张量: 所有分片恰好无重叠、无遗漏地铺满整个全局张量;
        - 复制张量: 每个进程都持有一份完整副本, 每个位置被覆盖 world 次。
        """
        counts = np.zeros(meta.shape, dtype=np.int32)
        for chunk in meta.chunks:
            counts[chunk.global_slice] += 1
        if meta.axis is None:
            expected = len(meta.chunks)
            if not np.all(counts == expected):
                raise ValueError(
                    f"复制张量 {meta.name!r} 的每个位置都应有 {expected} 份副本, "
                    f"实际计数范围 {counts.min()}..{counts.max()}"
                )
        else:
            if not np.all(counts == 1):
                raise ValueError(
                    f"切分张量 {meta.name!r} 的分片存在重叠或遗漏 "
                    f"(每位置覆盖次数应为 1, 实际 {counts.min()}..{counts.max()})"
                )

    def close(self, training_state: Mapping | None = None) -> None:
        """刷盘并写出本进程的 sidecar。

        - 提供了 barrier 的真实多进程场景: 所有进程在 barrier 处汇合后,
          由 rank 0 汇总 sidecar 生成 manifest.json, 再一起返回;
        - barrier=None 的单进程顺序模拟: 本方法只写分片和 sidecar,
          全部 rank 写完后需显式调用 :func:`finalize_checkpoint` 汇总。
        """
        if self._closed:
            return
        try:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
            self._write_sidecar(dict(training_state or {}))
            if self._barrier is not None:
                self._barrier()  # 等所有进程的 sidecar 落盘
                if self.rank == 0:
                    manifest = self._merge_sidecars()
                    write_manifest(manifest_path(self.ckpt_dir), manifest)
                self._barrier()  # 等 manifest.json 写完, 所有进程再一起返回
                os.remove(
                    os.path.join(self.ckpt_dir, f".sidecar-rank{self.rank:05d}.json")
                )
        finally:
            self._closed = True

    def __enter__(self) -> "CheckpointWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # 仅在未正常关闭时兜底; 正常流程应显式调用 close(training_state=...)
        if not self._closed:
            self.close()


def save_checkpoint(
    ckpt_dir: str,
    rank: int,
    world_size: int,
    tensors: Mapping[str, tuple[np.ndarray, Spec, tuple[int, ...]]],
    training_state: Mapping | None = None,
    barrier: Callable[[], None] | None = None,
) -> None:
    """一次性保存的便捷封装。tensors: name -> (本地数组, 切分规则, 全局形状)。

    真实多进程 (提供 barrier) 时本函数返回即代表整个检查点落盘完成;
    单进程顺序模拟 (barrier=None) 时各 rank 只写自己的分片, 全部写完后
    还需调用一次 :func:`finalize_checkpoint` 生成 manifest.json。
    """
    writer = CheckpointWriter(ckpt_dir, rank, world_size, barrier=barrier)
    for name, (arr, spec, global_shape) in tensors.items():
        writer.add_tensor(name, arr, spec, global_shape)
    writer.close(training_state=training_state)


def finalize_checkpoint(ckpt_dir: str, world_size: int) -> Manifest:
    """单进程顺序模拟保存时, 在所有 rank 写完后汇总 manifest.json。

    真实多进程场景下 rank 0 已在 ``close`` 里完成汇总, 不需要调用本函数。
    """
    # 借用一个 rank 0 writer 的纯函数逻辑 (不打开分片文件)
    merger = CheckpointWriter.__new__(CheckpointWriter)
    merger.ckpt_dir = ckpt_dir
    merger.rank = 0
    merger.world_size = world_size
    manifest = merger._merge_sidecars()
    write_manifest(manifest_path(ckpt_dir), manifest)
    for r in range(world_size):
        os.remove(os.path.join(ckpt_dir, f".sidecar-rank{r:05d}.json"))
    return manifest
