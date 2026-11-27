"""检查点清单 (manifest) 数据结构与 JSON 读写。

磁盘布局::

    ckpt_dir/
      manifest.json          # 整个检查点的唯一说明文件
      shard-rank00000.npyraw # 每个进程一个原始二进制分片, 只含它自己的数据
      shard-rank00001.npyraw
      ...

清单里记录每个张量的完整形状、dtype、保存时的切分轴, 以及每一块覆盖的
全局元素区间和它落在哪个分片文件的什么字节偏移上。加载端只凭清单就能
在不读取任何张量数据的情况下规划出每个进程要读哪些文件的哪些区域。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np

MANIFEST_NAME = "manifest.json"
SHARD_PREFIX = "shard-rank"
SHARD_SUFFIX = ".npyraw"
MANIFEST_VERSION = 1


def shard_filename(rank: int) -> str:
    return f"{SHARD_PREFIX}{rank:05d}{SHARD_SUFFIX}"


def manifest_path(ckpt_dir: str) -> str:
    return os.path.join(ckpt_dir, MANIFEST_NAME)


def _slice_to_json(sl: slice) -> list[int]:
    if sl.step is not None and sl.step != 1:
        raise ValueError("清单中只表示连续区间 (step=1)")
    return [int(sl.start), int(sl.stop), 1]


def _slice_from_json(lst: list[int]) -> slice:
    start, stop, step = lst
    return slice(int(start), int(stop), int(step))


@dataclass
class Chunk:
    """一个进程写出的一张张量的一块连续数据。

    global_slice: 该块在全局张量上覆盖的区间, 每个维度一个半开切片。
      按行/列切时只有切分轴上的区间不是整段; 复制时所有维度都是整段。
    file/offset/nbytes: 该块原始字节在分片文件中的位置。块内按 C 顺序
      (row-major) 连续存放, 和 ``np.ascontiguousarray`` 的内存布局一致。
    """

    tensor_name: str
    source_rank: int
    axis: int | None
    global_slice: tuple[slice, ...]
    shape: tuple[int, ...]
    file: str
    offset: int
    nbytes: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["global_slice"] = [_slice_to_json(s) for s in self.global_slice]
        d["shape"] = list(self.shape)
        d["axis"] = self.axis
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(
            tensor_name=d["tensor_name"],
            source_rank=int(d["source_rank"]),
            axis=d["axis"],
            global_slice=tuple(_slice_from_json(x) for x in d["global_slice"]),
            shape=tuple(int(x) for x in d["shape"]),
            file=d["file"],
            offset=int(d["offset"]),
            nbytes=int(d["nbytes"]),
        )


@dataclass
class TensorMeta:
    name: str
    shape: tuple[int, ...]
    dtype: str
    axis: int | None  # 保存时的切分轴; None 表示整份复制
    chunks: list[Chunk] = field(default_factory=list)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def itemsize(self) -> int:
        return np.dtype(self.dtype).itemsize

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.itemsize

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "axis": self.axis,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TensorMeta":
        return cls(
            name=d["name"],
            shape=tuple(int(x) for x in d["shape"]),
            dtype=d["dtype"],
            axis=d["axis"],
            chunks=[Chunk.from_dict(c) for c in d["chunks"]],
        )


@dataclass
class Manifest:
    save_world_size: int
    tensors: dict[str, TensorMeta]
    training_state: dict = field(default_factory=dict)
    version: int = MANIFEST_VERSION

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "save_world_size": self.save_world_size,
            "training_state": self.training_state,
            "tensors": {name: t.to_dict() for name, t in self.tensors.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Manifest":
        return cls(
            version=int(d.get("version", 0)),
            save_world_size=int(d["save_world_size"]),
            training_state=d.get("training_state", {}),
            tensors={
                name: TensorMeta.from_dict(td) for name, td in d["tensors"].items()
            },
        )


def write_manifest(path: str, manifest: Manifest) -> None:
    """原子地写清单: 先写临时文件再 rename, 避免其他进程读到半截 JSON。"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def read_manifest(path: str) -> Manifest:
    with open(path, "r", encoding="utf-8") as f:
        return Manifest.from_dict(json.load(f))
