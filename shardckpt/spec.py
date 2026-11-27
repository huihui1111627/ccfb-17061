"""张量在进程间的切分规则。

一个 ``Spec`` 描述某张逻辑张量在 ``world_size`` 个进程上的放置方式:

- ``axis=None``: 整份复制, 每个进程都持有完整张量;
- ``axis=k`` (0 或 1): 沿第 k 个轴近似均分, 不能整除时前面的进程多拿一行/一列。

切分规则对保存端和加载端是同一套确定性规则, 因此两端进程数不同也能算出
彼此对应的全局坐标区间。
"""

from __future__ import annotations

from dataclasses import dataclass

AXIS_ROW = 0
AXIS_COL = 1
AXIS_REPLICATED = None


def axis_range(dim: int, world_size: int, rank: int) -> tuple[int, int]:
    """返回 rank 号进程在长度为 dim 的轴上分到的半开区间 [start, stop)。

    采用"前面的进程多分余数"的确定性规则: 例如 dim=10, world_size=3 时,
    各进程得到 [0,4), [4,7), [7,10), 块大小分别是 4/3/3。
    """
    if world_size <= 0:
        raise ValueError(f"world_size 必须为正数, 得到 {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank={rank} 超出 world_size={world_size} 范围")
    base, extra = divmod(dim, world_size)
    start = rank * base + min(rank, extra)
    stop = start + base + (1 if rank < extra else 0)
    return start, stop


def all_ranges(dim: int, world_size: int) -> list[tuple[int, int]]:
    """返回所有进程在某条轴上的区间列表。"""
    return [axis_range(dim, world_size, r) for r in range(world_size)]


def local_shape(shape: tuple[int, ...], world_size: int, spec: "Spec") -> tuple[int, ...]:
    """给定全局形状和切分规则, 返回单个进程本地张量的形状。"""
    if spec.axis is None:
        return tuple(shape)
    ranges = all_ranges(shape[spec.axis], world_size)
    start, stop = ranges[spec.rank]
    out = list(shape)
    out[spec.axis] = stop - start
    return tuple(out)


@dataclass(frozen=True)
class Spec:
    """一张张量在某个进程布局下的放置方式。

    Attributes:
        axis: 切分轴, 0=按行, 1=按列, None=整份复制。
        rank: 当前进程号。
        world_size: 进程总数。
    """

    axis: int | None
    rank: int
    world_size: int

    def __post_init__(self) -> None:
        if self.world_size <= 0:
            raise ValueError("world_size 必须为正数")
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank={self.rank} 超出 world_size={self.world_size}")
        if self.axis not in (0, 1, None):
            raise ValueError(f"目前只支持按行(0)/按列(1)/复制(None), 得到 axis={self.axis}")

    @classmethod
    def row(cls, rank: int, world_size: int) -> "Spec":
        return cls(AXIS_ROW, rank, world_size)

    @classmethod
    def col(cls, rank: int, world_size: int) -> "Spec":
        return cls(AXIS_COL, rank, world_size)

    @classmethod
    def replicated(cls, rank: int, world_size: int) -> "Spec":
        return cls(AXIS_REPLICATED, rank, world_size)

    @property
    def is_replicated(self) -> bool:
        return self.axis is None

    def range_on(self, dim: int) -> tuple[int, int]:
        """本进程在长度为 dim 的切分轴上拿到的全局半开区间。"""
        if self.axis is None:
            return 0, dim
        return axis_range(dim, self.world_size, self.rank)

    def local_shape_for(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return local_shape(shape, self.world_size, self)

    def to_dict(self) -> dict:
        return {"axis": self.axis, "rank": self.rank, "world_size": self.world_size}

    @classmethod
    def from_dict(cls, d: dict) -> "Spec":
        return cls(axis=d["axis"], rank=d["rank"], world_size=d["world_size"])
