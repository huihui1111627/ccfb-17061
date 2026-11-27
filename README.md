# shardckpt — 多进程分片检查点库

纯 Python + numpy 的训练检查点库, 解决"保存时的进程数/切法和加载时不一样"
的问题。保存端每个进程只写自己那一份; 加载端按区域读取自己需要的字节,
不需要把完整张量读进内存, 重切结果与"先拼完整再切"逐位一致。

## 磁盘布局

```
ckpt_dir/
  manifest.json           # 唯一说明文件: 每张量形状/dtype/切法/每块的文件与字节区间
  shard-rank00000.npyraw  # 每个进程一个原始二进制分片 (C 顺序)
  shard-rank00001.npyraw
  ...
```

`manifest.json` 是自描述的: 外部程序只凭它就能定位任意张量的任意元素在
哪个文件的哪个偏移, 直接 `os.pread` 取字节, 不需要加载整个检查点, 也不
依赖本库之外的任何格式。

## 切分规则

| Spec | 含义 |
|---|---|
| `Spec.row(rank, world_size)` | 按第 0 轴 (行) 近似均分 |
| `Spec.col(rank, world_size)` | 按第 1 轴 (列) 近似均分 |
| `Spec.replicated(rank, world_size)` | 整份复制, 每进程一份完整副本 |

不能整除时余数确定性地分给前面的进程: `dim=13, world=8 → 2,2,2,2,2,1,1,1`。
保存端和加载端用同一套规则计算全局坐标区间, 因此两端进程数、切分轴都可以
不同 (8 进程按行存 → 6 进程按列读等)。

## 保存 (每个进程只写自己那份)

```python
from shardckpt import CheckpointWriter, Spec

writer = CheckpointWriter(ckpt_dir, rank=rank, world_size=8, barrier=barrier)
writer.add_tensor("W1", local_W1, Spec.row(rank, 8), global_shape=(13, 10))
writer.add_tensor("b1", local_b1, Spec.replicated(rank, 8), global_shape=(10,))
writer.close(training_state={"step": 10})   # rank 0 汇总 manifest.json
```

单进程顺序模拟各 rank 时 (无 barrier), 各 rank 写完后调用一次
`finalize_checkpoint(ckpt_dir, world_size)` 汇总。

## 加载 (不同进程数/切法, 按区域读取)

```python
from shardckpt import load_checkpoint, Spec

# 保存时 8 进程按行, 加载时 6 进程按列
arrs, plan, state = load_checkpoint(
    ckpt_dir,
    {"W1": Spec.col(rank, 6), "b1": Spec.replicated(rank, 6)},
    rank=rank, world_size=6,
)
# plan.total_read_nbytes == plan.total_need_nbytes  (读多少就需要多少)
```

只加载部分张量 (推理上线, 跳过优化器状态):

```python
arrs, plan, _ = load_checkpoint(ckpt_dir, specs, rank, world_size=2,
                                only={"W1", "b1", "W2", "b2"})
```

外部程序直接按区域读, 不加载整个检查点:

```python
from shardckpt import read_region
block = read_region(ckpt_dir, "W1", (slice(2, 5), slice(0, 4)))  # 全局坐标
```

## 网页查看器

```bash
python -m shardckpt.webviewer demos/ckpt_demo --port 8000
```

页面展示:

1. 每个张量的完整形状、dtype、保存切法、切成几块;
2. 每块在哪个分片文件的什么字节区间、覆盖全局张量的哪个区域;
3. 指定新的进程数和每张量的新切法后, 每个进程从哪些文件读哪些区域
   (文件/偏移/字节数/本地落点), 以及读取字节数与需要量是否对得上。
   规划过程不读取任何张量数据。

## 为什么重切是逐位一致的

加载规划 (`build_load_plan`) 把"本进程需要的全局区间"和清单里每个分片块
做交集, 交集拆成若干条在分片文件里连续的字节段 (`Segment`), 用 `os.pread`
按 (文件, 偏移, 长度) 取出后填进本地张量。整个过程只搬运元素坐标, 不做
求和/规约/类型转换, 所以和"先 `concatenate` 出完整张量再按新规则切"的
结果逐位相同。`pread` 不改变文件描述符偏移, 多组进程可以同时用不同切法
读同一检查点而互不影响。

## 自测

```bash
python -m tests.selftest          # 247 项检查, 全部通过则退出码 0
python -m tests.selftest --keep   # 保留临时检查点目录
```

覆盖内容:

- 行/列/复制三种切法, 8 进程存 → 6/3/1 进程用不同切法加载, 与先拼再切
  逐位一致; 不能整除的不等块边界;
- 每个进程实际 `pread` 的字节数 == 方案需要的数据量 (总量和分文件都核对);
- 只加载参数不加载动量; 外部程序按区域读取; 多组切法并发加载互不影响;
- 固定种子训练小 MLP (SGD-momentum, 参数与动量一起进检查点): 8 进程训到
  第 10 步存检查点, 分别用 6/3/1 进程恢复续训, 每一步的 loss 与单进程
  参考训练**逐位相同** (浮点误差为 0), 检查点时刻的参数/动量与参考逐位一致。

## 目录

```
shardckpt/
  spec.py       # 切分规则与全局坐标区间
  manifest.py   # manifest.json 数据结构与读写
  save.py       # CheckpointWriter: 每进程只写自己的分片
  load.py       # 读规划、按区域 pread、read_region 外部接口
  training.py   # 固定种子小 MLP + SGD-momentum 参考训练
  runner.py     # multiprocessing 多进程训练/恢复模拟
  webviewer.py  # 标准库实现的网页查看器
tests/selftest.py
demos/         # 演示检查点生成脚本与产物
```
