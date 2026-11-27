"""检查点加载: 按区域读取, 支持与保存时不同的进程数和切法。

核心思路: 加载端不把任何完整张量读进内存, 而是先根据清单做"读规划"——
本进程需要的全局区间与清单里每个分片块做交集, 把交集拆成若干条在分片
文件里连续的字节段 (segment), 然后用 ``os.pread`` 按 (文件, 偏移, 长度)
直接取字节, 填进本地输出张量对应的位置。

由于所有重切都只是同一份全局元素的坐标搬运 (不做任何求和/规约), 加载
结果与"先拼出完整张量再按新切法切"天然逐位一致。
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .manifest import Chunk, Manifest, manifest_path, read_manifest
from .spec import Spec


@dataclass
class FileRead:
    """一次连续的文件区域读取。"""

    file: str
    offset: int  # 相对分片文件的字节偏移
    nbytes: int


@dataclass
class Segment:
    """一条连续读取及其在本地输出张量中的落点。"""

    file: str
    file_offset: int
    nbytes: int
    target_slice: tuple[slice, ...]  # 在本进程本地输出数组上的切片
    view_shape: tuple[int, ...]  # 读出来的字节 reshape 成的形状


@dataclass
class TensorLoadPlan:
    name: str
    local_shape: tuple[int, ...]
    dtype: str
    need_nbytes: int  # 本进程逻辑上需要的数据量
    segments: list[Segment] = field(default_factory=list)
    files: dict[str, FileRead] = field(default_factory=dict)
    # 每个文件实际读取的字节数 (各段之和; 与 files 里的区间跨度不同,
    # 因为同一文件里属于本张量的段之间可能夹着别的张量的数据)
    read_bytes_by_file: dict[str, int] = field(default_factory=dict)

    @property
    def read_nbytes(self) -> int:
        """实际会从磁盘读取的字节数 (每段 nbytes 之和)。"""
        return sum(s.nbytes for s in self.segments)


@dataclass
class LoadPlan:
    ckpt_dir: str
    rank: int
    world_size: int
    tensor_plans: dict[str, TensorLoadPlan]
    skipped: list[str]

    @property
    def total_need_nbytes(self) -> int:
        return sum(p.need_nbytes for p in self.tensor_plans.values())

    @property
    def total_read_nbytes(self) -> int:
        return sum(p.read_nbytes for p in self.tensor_plans.values())

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的结构, 供网页展示加载方案。"""
        out = {
            "ckpt_dir": self.ckpt_dir,
            "rank": self.rank,
            "world_size": self.world_size,
            "total_need_nbytes": self.total_need_nbytes,
            "total_read_nbytes": self.total_read_nbytes,
            "tensors": {},
            "skipped": self.skipped,
        }
        for name, p in self.tensor_plans.items():
            out["tensors"][name] = {
                "local_shape": list(p.local_shape),
                "dtype": p.dtype,
                "need_nbytes": p.need_nbytes,
                "read_nbytes": p.read_nbytes,
                "segments": [
                    {
                        "file": s.file,
                        "file_offset": s.file_offset,
                        "nbytes": s.nbytes,
                        "target_slice": [
                            [sl.start, sl.stop, sl.step or 1] for sl in s.target_slice
                        ],
                        "view_shape": list(s.view_shape),
                    }
                    for s in p.segments
                ],
                "files": [
                    {
                        "file": fr.file,
                        "offset": fr.offset,
                        "nbytes": fr.nbytes,
                        "actual_read_nbytes": p.read_bytes_by_file[fr.file],
                    }
                    for fr in sorted(p.files.values(), key=lambda x: x.file)
                ],
            }
        return out


class CountingReader:
    """带字节计数的文件读取器。

    用 ``os.pread`` 而不是 read()+seek(): pread 不改变共享文件描述符的
    当前偏移, 因此多个进程/线程可以各自持有 fd 互不干扰地按区域读取,
    同一份检查点可以同时被几组进程用不同切法加载。
    """

    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        self._fds: dict[str, int] = {}
        self.bytes_read = 0
        self.reads_by_file: dict[str, int] = {}

    def _fd(self, file_name: str) -> int:
        if file_name not in self._fds:
            self._fds[file_name] = os.open(
                os.path.join(self.ckpt_dir, file_name), os.O_RDONLY
            )
        return self._fds[file_name]

    def pread(self, file_name: str, offset: int, nbytes: int) -> bytes:
        if nbytes == 0:
            return b""
        data = os.pread(self._fd(file_name), nbytes, offset)
        if len(data) != nbytes:
            raise OSError(
                f"读取 {file_name} @ {offset} 预期 {nbytes} 字节, 实际 {len(data)}"
            )
        self.bytes_read += nbytes
        self.reads_by_file[file_name] = self.reads_by_file.get(file_name, 0) + nbytes
        return data

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __enter__(self) -> "CountingReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _intersect(a: slice, b: slice) -> slice | None:
    start = max(a.start, b.start)
    stop = min(a.stop, b.stop)
    return slice(start, stop, 1) if start < stop else None


def _enumerate_segments(
    meta,
    chunk: Chunk,
    inter: tuple[slice, ...],
    target: tuple[slice, ...],
) -> list[Segment]:
    """把一个"分片块 ∩ 本进程需要区间"的交集拆成文件里连续的字节段。

    交集区域在块内是一个 n 维矩形; 沿最后一个轴它天然连续, 外层每个
    坐标组合对应一条 C 顺序的连续段。
    """
    itemsize = meta.itemsize
    chunk_shape = chunk.shape
    # 交集相对块自身坐标系的切片
    local = tuple(
        slice(s.start - cs.start, s.stop - cs.start, 1)
        for s, cs in zip(inter, chunk.global_slice)
    )
    last = local[-1]
    outer_axes = local[:-1]
    outer_ranges = [range(s.start, s.stop) for s in outer_axes]
    row_elems = last.stop - last.start

    segments: list[Segment] = []
    if not outer_ranges:
        # 一维张量: 整块交集就是一条连续段
        offset_elems = last.start
        segments.append(
            Segment(
                file=chunk.file,
                file_offset=chunk.offset + offset_elems * itemsize,
                nbytes=row_elems * itemsize,
                target_slice=target,
                view_shape=(row_elems,),
            )
        )
        return segments

    for outer in itertools.product(*outer_ranges):
        # 块内 C 顺序线性索引
        linear = 0
        for axis, idx in enumerate(outer):
            stride = int(np.prod(chunk_shape[axis + 1 :]))
            linear += idx * stride
        linear += last.start
        tgt = tuple(
            slice(
                target[a].start + (outer[a] - local[a].start),
                target[a].start + (outer[a] - local[a].start) + 1,
            )
            for a in range(len(outer))
        ) + (target[-1],)
        segments.append(
            Segment(
                file=chunk.file,
                file_offset=chunk.offset + linear * itemsize,
                nbytes=row_elems * itemsize,
                target_slice=tgt,
                view_shape=(1,) * len(outer) + (row_elems,),
            )
        )
    return segments


def build_tensor_plan(meta, spec: Spec) -> TensorLoadPlan:
    """为单个张量、单个进程构建读取方案 (不读任何数据)。"""
    local_shape = spec.local_shape_for(meta.shape)
    plan = TensorLoadPlan(
        name=meta.name,
        local_shape=local_shape,
        dtype=meta.dtype,
        need_nbytes=int(np.prod(local_shape)) * meta.itemsize,
    )

    # 本进程需要的全局区间
    need_global = [slice(0, d) for d in meta.shape]
    if spec.axis is not None:
        start, stop = spec.range_on(meta.shape[spec.axis])
        need_global[spec.axis] = slice(start, stop)
    need_global = tuple(need_global)

    # 复制加载时:
    # - 保存端本身是复制张量: 每个块都是完整副本, 确定性地只读 rank 0 块;
    # - 保存端是切分张量: 需要遍历所有分片才能拼出完整张量。
    chunks = meta.chunks
    if spec.axis is None and meta.axis is None:
        chunks = [c for c in chunks if c.source_rank == 0]
        if not chunks:
            raise ValueError(f"复制张量 {meta.name!r} 缺少 source_rank=0 的副本")

    for chunk in chunks:
        inter = tuple(
            iv for iv in (_intersect(n, c) for n, c in zip(need_global, chunk.global_slice))
            if iv is not None
        )
        if len(inter) != len(meta.shape):
            continue  # 该块与本进程需要的区域没有交集
        # 交集在本地输出上的切片
        target = tuple(
            slice(
                iv.start - need_global[a].start,
                iv.stop - need_global[a].start,
            )
            for a, iv in enumerate(inter)
        )
        for seg in _enumerate_segments(meta, chunk, inter, target):
            plan.segments.append(seg)
            plan.read_bytes_by_file[seg.file] = (
                plan.read_bytes_by_file.get(seg.file, 0) + seg.nbytes
            )
            fr = plan.files.get(seg.file)
            if fr is None:
                plan.files[seg.file] = FileRead(seg.file, seg.file_offset, seg.nbytes)
            else:
                # 同一文件的多次读取合并记录为 [min offset, max end) 区间,
                # 仅用于展示该进程碰过文件的哪一段; 实际读取量见
                # read_bytes_by_file (区间内可能有不属于本进程的间隙)。
                end = seg.file_offset + seg.nbytes
                fr.offset = min(fr.offset, seg.file_offset)
                fr.nbytes = max(fr.nbytes, end - fr.offset)

    # 自检: 规划出的读取量必须恰好等于需要的数据量
    if plan.read_nbytes != plan.need_nbytes:
        raise AssertionError(
            f"张量 {meta.name!r} 规划读取 {plan.read_nbytes} 字节, "
            f"但本地需要 {plan.need_nbytes} 字节"
        )
    plan.segments.sort(key=lambda s: (s.file, s.file_offset))
    return plan


def build_load_plan(
    manifest: Manifest,
    specs: Mapping[str, Spec],
    rank: int,
    world_size: int,
    ckpt_dir: str,
    only: set[str] | None = None,
) -> LoadPlan:
    """根据清单和新的进程布局, 为 rank 号进程构建完整加载方案。

    specs: 每个张量在新布局下的切分规则 (axis/rank/world_size)。
    only: 若给定, 只加载名字在集合里的张量 (例如推理时跳过优化器状态)。
    """
    for name, spec in specs.items():
        if name not in manifest.tensors:
            raise KeyError(f"清单中没有张量 {name!r}")
        if spec.rank != rank or spec.world_size != world_size:
            raise ValueError("spec 的 rank/world_size 与加载布局不一致")
    plans: dict[str, TensorLoadPlan] = {}
    skipped: list[str] = []
    for name, meta in manifest.tensors.items():
        if only is not None and name not in only:
            skipped.append(name)
            continue
        if name not in specs:
            raise KeyError(f"缺少张量 {name!r} 在新布局下的 Spec")
        plans[name] = build_tensor_plan(meta, specs[name])
    return LoadPlan(
        ckpt_dir=ckpt_dir, rank=rank, world_size=world_size,
        tensor_plans=plans, skipped=skipped,
    )


def execute_plan(
    plan: LoadPlan, reader: CountingReader | None = None
) -> dict[str, np.ndarray]:
    """按方案逐段 pread, 拼出本进程的本地张量 (不读任何完整张量)。"""
    own_reader = reader is None
    if own_reader:
        reader = CountingReader(plan.ckpt_dir)
    try:
        out: dict[str, np.ndarray] = {}
        for name, tp in plan.tensor_plans.items():
            arr = np.empty(tp.local_shape, dtype=np.dtype(tp.dtype))
            for seg in tp.segments:
                raw = reader.pread(seg.file, seg.file_offset, seg.nbytes)
                block = np.frombuffer(raw, dtype=tp.dtype).reshape(seg.view_shape)
                arr[seg.target_slice] = block
            out[name] = arr
        return out
    finally:
        if own_reader:
            reader.close()


def load_checkpoint(
    ckpt_dir: str,
    specs: Mapping[str, Spec],
    rank: int,
    world_size: int,
    only: set[str] | None = None,
    reader: CountingReader | None = None,
) -> tuple[dict[str, np.ndarray], LoadPlan, dict]:
    """便捷入口: 返回 (本地张量字典, 加载方案, 训练状态)。"""
    manifest = read_manifest(manifest_path(ckpt_dir))
    plan = build_load_plan(manifest, specs, rank, world_size, ckpt_dir, only=only)
    arrays = execute_plan(plan, reader=reader)
    return arrays, plan, manifest.training_state


def read_region(
    ckpt_dir: str,
    tensor_name: str,
    region: tuple[slice, ...] | None = None,
    reader: CountingReader | None = None,
) -> np.ndarray:
    """供外部程序使用: 不加载整个检查点, 直接按区域读一张量的一部分。

    region 用全局张量坐标表示, 例如 ``(slice(2, 5), slice(0, 10))``;
    为 None 时读取完整张量 (同样是按段读取, 不走"整块载入再切")。
    """
    manifest = read_manifest(manifest_path(ckpt_dir))
    if tensor_name not in manifest.tensors:
        raise KeyError(f"清单中没有张量 {tensor_name!r}")
    meta = manifest.tensors[tensor_name]
    if region is None:
        region = tuple(slice(0, d) for d in meta.shape)
    if len(region) != len(meta.shape):
        raise ValueError(f"region 维度 {len(region)} 与张量维度 {len(meta.shape)} 不符")
    region = tuple(
        slice(0 if s.start is None else s.start,
              meta.shape[a] if s.stop is None else s.stop)
        for a, s in enumerate(region)
    )
    for a, s in enumerate(region):
        if not (0 <= s.start <= s.stop <= meta.shape[a]):
            raise ValueError(f"第 {a} 维区域 {s} 越界 (dim={meta.shape[a]})")

    out_shape = tuple(s.stop - s.start for s in region)
    out = np.empty(out_shape, dtype=np.dtype(meta.dtype))
    own_reader = reader is None
    if own_reader:
        reader = CountingReader(ckpt_dir)
    try:
        for chunk in meta.chunks:
            inter = tuple(
                iv for iv in (_intersect(r, c) for r, c in zip(region, chunk.global_slice))
                if iv is not None
            )
            if len(inter) != len(meta.shape):
                continue
            target = tuple(
                slice(iv.start - region[a].start, iv.stop - region[a].start)
                for a, iv in enumerate(inter)
            )
            for seg in _enumerate_segments(meta, chunk, inter, target):
                raw = reader.pread(seg.file, seg.file_offset, seg.nbytes)
                block = np.frombuffer(raw, dtype=meta.dtype).reshape(seg.view_shape)
                out[seg.target_slice] = block
        return out
    finally:
        if own_reader:
            reader.close()
