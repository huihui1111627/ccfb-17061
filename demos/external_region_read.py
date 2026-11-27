"""外部程序按区域读取检查点的示例。

不 import 任何训练代码, 只用 shardckpt 的 read_region / manifest 接口:
- 列出检查点里有什么;
- 只读 W1 的一个 3x4 子区域 (内部按 pread 取字节, 不加载整个检查点);
- 只读推理需要的参数, 跳过优化器状态。

用法: python demos/external_region_read.py demos/ckpt_demo
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shardckpt import CountingReader, read_manifest, read_region
from shardckpt.manifest import manifest_path


def main(ckpt_dir: str) -> None:
    manifest = read_manifest(manifest_path(ckpt_dir))
    print(f"检查点: {os.path.abspath(ckpt_dir)}")
    print(f"保存进程数: {manifest.save_world_size}, 训练状态: {manifest.training_state}")
    print("张量清单:")
    for name, meta in sorted(manifest.tensors.items()):
        print(f"  {name:6s} shape={tuple(meta.shape)!s:14s} dtype={meta.dtype:8s} "
              f"块数={len(meta.chunks)}")

    # 1) 按区域读: W1 的第 2..4 行、第 0..3 列
    reader = CountingReader(ckpt_dir)
    region = read_region(ckpt_dir, "W1", (slice(2, 5), slice(0, 4)), reader=reader)
    print(f"\nread_region W1[2:5, 0:4] -> shape={region.shape}")
    print(region)
    print(f"实际从磁盘读取 {reader.bytes_read} 字节 "
          f"(3x4 个 float64 = {3 * 4 * 8} 字节), 没有读完整张 W1")

    # 2) 单元素读取, 验证字节计数精确到一个标量
    one = read_region(ckpt_dir, "W1", (slice(0, 1), slice(0, 1)), reader=reader)
    print(f"\nW1[0,0]={one[0, 0]}, 本次只读 {8} 字节")
    reader.close()

    # 3) 只加载推理参数 (不碰优化器状态), 用 Spec 走标准加载入口
    from shardckpt import Spec, load_checkpoint
    param_names = [n for n in manifest.tensors if not n.startswith("m_")]
    specs = {n: Spec.replicated(0, 1) for n in param_names}
    arrs, plan, _ = load_checkpoint(ckpt_dir, specs, rank=0, world_size=1,
                                    only=set(param_names))
    print(f"\n推理加载: 返回 {sorted(arrs)}, 跳过 {sorted(plan.skipped)}")
    print(f"读取 {plan.total_read_nbytes} 字节, 需要 {plan.total_need_nbytes} 字节, "
          f"对得上: {plan.total_read_nbytes == plan.total_need_nbytes}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_demo"))
