"""shardckpt: 面向多进程训练的分片检查点库。

只依赖 Python 标准库和 numpy。核心能力:

- 保存时每个进程只写自己那一份张量分片, 外加一份 JSON 清单描述整个检查点;
- 加载时允许使用与保存时不同的进程数和切分轴, 每个进程按区域读取自己需要的字节,
  不会把整个张量读进内存;
- 任意切法之间的重切结果与"先拼完整张量再切"逐位一致;
- 支持只加载部分张量 (例如推理时只加载参数), 支持外部程序直接按区域读取。
"""

from .spec import Spec, axis_range, all_ranges, local_shape
from .manifest import TensorMeta, Chunk, Manifest, write_manifest, read_manifest
from .save import CheckpointWriter, save_checkpoint, finalize_checkpoint
from .load import (
    LoadPlan,
    build_load_plan,
    load_checkpoint,
    read_region,
    CountingReader,
)

__all__ = [
    "Spec",
    "axis_range",
    "all_ranges",
    "local_shape",
    "TensorMeta",
    "Chunk",
    "Manifest",
    "write_manifest",
    "read_manifest",
    "CheckpointWriter",
    "save_checkpoint",
    "finalize_checkpoint",
    "LoadPlan",
    "build_load_plan",
    "load_checkpoint",
    "read_region",
    "CountingReader",
]
