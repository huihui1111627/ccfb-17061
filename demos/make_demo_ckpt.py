"""生成一个演示检查点, 供网页查看器和手动实验使用。

做的事情:
1. 固定种子初始化小 MLP 的参数和零动量;
2. 用 8 个进程模拟训练到第 10 步, 各进程只写自己的分片;
3. 检查点保存在 demos/ckpt_demo/ 下 (manifest.json + 8 个分片文件)。

之后可以:
  python -m shardckpt.webviewer demos/ckpt_demo
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shardckpt.runner import run_distributed
from shardckpt.training import CHECKPOINT_STEP, make_layout

DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_demo")


def main() -> None:
    os.makedirs(DEMO_DIR, exist_ok=True)
    # 清掉旧文件, 保证演示目录干净
    for f in os.listdir(DEMO_DIR):
        os.remove(os.path.join(DEMO_DIR, f))
    layout = make_layout(8)
    print(f"用 8 个进程训练 {CHECKPOINT_STEP} 步, 检查点写入 {DEMO_DIR} ...")
    results = run_distributed(
        world_size=8,
        layout_axes=layout,
        ckpt_dir=DEMO_DIR,
        save_step=CHECKPOINT_STEP,
        total_steps=CHECKPOINT_STEP,
    )
    print(f"完成。{len(results)} 个进程均成功, 末步 loss={results[0].losses[-1][1]:.6f}")
    print("目录内容:")
    for f in sorted(os.listdir(DEMO_DIR)):
        size = os.path.getsize(os.path.join(DEMO_DIR, f))
        print(f"  {f:28s} {size:8d} B")
    print("\n启动网页查看器:")
    print(f"  python -m shardckpt.webviewer {DEMO_DIR}")


if __name__ == "__main__":
    main()
