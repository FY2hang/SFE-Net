# SFE-Net 复现指南

本指南覆盖 SFE-Net 与 RT-DETR-R18 的独立训练、三种子评估、模块消融、关系特征敏感性分析、复杂度统计和推理测速。仓库只提供代码、配置和测试工具。数据集由使用者按授权获取，权重由训练生成。请在项目根目录使用 Bash 执行命令。

## 1. 环境

从源码包解压进入 `SFE-Net`，或从 GitHub 获取对应提交。使用独立环境，避免同名的 PyPI 包覆盖仓库内的 `ultralytics`。

```bash
# 已解压源码包时跳过以下两行
git clone https://github.com/FY2hang/SFE-Net.git
cd SFE-Net

conda create -n sfe python=3.10 -y
conda activate sfe
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-sfe.txt
python -m pip check
python -c "import torch, ultralytics; print(ultralytics.__file__, torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

本地 CPU 测试在 Linux、Python 3.10 和上述 CUDA 版 PyTorch 下进行。部分模块导入时依赖 Triton，CPU 自检也建议保留该构建。GPU 训练前运行 `nvidia-smi`，确认驱动与所装 PyTorch 兼容，并确认上条命令输出的模块路径指向当前项目、CUDA 状态为 `True`。若 OpenCV 缺少 `libGL.so.1`，请安装系统的 libGL 运行库。

## 2. 先用小样本验证流程

```bash
python tests/make_fixture.py
python train.py --root datasets/toy --output runs/toy --epochs 1 --batch 2 --workers 0 --imgsz 160 --warmup-steps 0 --device cpu
python evaluate.py --root datasets/toy --weights runs/toy/fit/weights/best.pt --output runs/toy-eval --imgsz 160 --workers 0 --device cpu
python detect.py --weights runs/toy/fit/weights/best.pt --source datasets/toy/images/test/toy0.png --output runs/toy-pred --imgsz 160 --device cpu
```

依次检查 `runs/toy/fit/weights/best.pt`、`runs/toy-eval/metrics.json` 和 `runs/toy-pred/predictions/`。三个划分重复使用同一组四张合成图，仅用于检查流程。训练一轮后没有检出目标也可能是正常现象。各脚本要求输出目录事先不存在，重复运行时请指定新目录。已有 `datasets/toy` 时可跳过生成步骤。

## 3. 数据集

| 参数 | 建议数据根目录 | 类别数 | 训练 / 验证 / 最终评估图像数 | 最终评估划分 |
|---|---|---:|---|---|
| `visdrone` | `datasets/VisDrone2019` | 10 | 6471 / 548 / 1610 | test-dev 放入 test |
| `aitod` | `datasets/AI-TOD` | 8 | 11214 / 2804 / 14018 | test |
| `codrone` | `datasets/CODrone` | 12 | 5002 / 2000 / 2000 | val，沿用验证集 |

数据集项目链接见 [README](../README.md#3-prepare-the-datasets)。保持官方划分。以 VisDrone 为例，确保每层只放图片或对应标注，数据目录可写入标签索引缓存。

```text
datasets/VisDrone2019/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

CODrone 只需要 train 和 val。使用水平框标注。每张 JPG、JPEG 或 PNG 对应一个同名 .txt 文件，背景图片保留空文件。同一划分内文件主名唯一。每个目标一行，格式为 `class_id cx cy w h`。原图宽高为 W 和 H，左上角为 (x,y)，框宽高为 (a,b)，后四项依次计算为 `(x+a/2)/W (y+b/2)/H a/W b/H`。例如在 640 × 480 的 VisDrone 图像中，左上角 (160,120)、宽高 (320,240) 的 car 标注为 `3 0.5 0.5 0.5 0.5`。

类别从 0 编号，严格遵循 `train.py` 中的 `CLASSES` 顺序。

```text
visdrone  pedestrian people bicycle car van truck tricycle awning-tricycle bus motor
aitod     airplane bridge storage-tank ship swimming-pool vehicle person wind-mill
codrone   car truck traffic-sign people motor bicycle traffic-light tricycle bridge bus boat ship
```

VisDrone 只保留有效的 1 至 10 类并将编号减 1，排除忽略区域和第 11 类。其他数据集按类别名映射。评估使用转换后水平框的 COCO 指标，未实现赛事服务器专用的忽略区域处理。若测试集无标注，只能运行推理。切勿将验证集复制成测试集。更改标签后须重建对应的标签缓存。

## 4. 三种子训练和评估

先运行一个数据集。切换数据集时同时修改 `DATA` 和 `ROOT`。命令依次启动两个模型各三个独立训练任务。每个任务结束后，使用验证阶段选出的 EMA 权重评估。

```bash
set -e
DATA=visdrone
ROOT="$PWD/datasets/VisDrone2019"
# DATA=aitod; ROOT="$PWD/datasets/AI-TOD"
# DATA=codrone; ROOT="$PWD/datasets/CODrone"
for model in baseline full; do
  for seed in 0 1 2; do
    run="runs/$DATA/$model/seed$seed"
    python train.py --dataset "$DATA" --root "$ROOT" --variant "$model" \
      --seed "$seed" --device 0 --epochs 300 --batch 4 --imgsz 640 \
      --workers 4 --warmup-steps 2000 --output "$run"
    python evaluate.py --dataset "$DATA" --root "$ROOT" --weights "$run/fit/weights/best.pt" \
      --device 0 --imgsz 640 --batch 4 --workers 4 --output "$run/eval"
  done
  python summarize.py runs/"$DATA"/"$model"/seed{0,1,2}/eval/metrics.json
done
```

- 单 GPU，FP32，随机初始化，关闭早停。优化器 AdamW，初始学习率 0.0001，线性调度的末端比例 0.7，权重衰减 0.0001，名义批量 4。本分支的 `warmup_epochs` 字段按迭代步计数，默认预热 2000 步。
- Mosaic、MixUp 概率各 0.5，300 轮训练的最后 30 轮关闭。水平翻转概率 0.5，平移 0.1，缩放 0.5，HSV 扰动为 0.015、0.7、0.4。
- `protocol.yaml` 保存模型变体、配置和训练参数。`fit/args.yaml` 的 model 字段记录模板路径，变体由 `train.py` 构建，额外的结构替换见 `sfe_variants.py`。保存提交号、`python -m pip freeze`、GPU 型号、驱动版本、数据划分和转换设置，便于复查。
- 按验证集的 `0.1 × AP50 + 0.9 × AP` 选择 `fit/weights/best.pt`。CODrone 在同一验证集选模和报告指标，应注明此限制。评估脚本按每个查询的最高分类分数导出 300 个预测，不执行 NMS。按原图尺度使用 COCO 面积范围、0.50 至 0.95 间隔 0.05 的 IoU 阈值、101 个召回率采样点和 maxDets 300。
- 以 `eval/metrics.json` 为统计来源，`eval/ground_truth.json` 与 `eval/val/predictions.json` 可用于复核。汇总脚本核对种子、划分、图像数量、输入尺寸、变体和评估设置，以百分制原始指标计算均值和样本标准差，分母为 2，最后显示一位小数。缺少有效目标的面积分组显示 n/a。

## 5. 消融和敏感性分析

把上节 `for model in baseline full` 中的模型列表替换为目标配置。每种新结构独立训练，已有的相同配置可以复用，其余设置保持一致。

| 对照 | `--variant` | 说明 |
|---|---|---|
| 组件组合 | `baseline rxfa csp gc rxfa-csp rxfa-gc csp-gc full` | 三个模块的八种组合 |
| 关系编码 | `rxfa-csp rs-ra iou giou gwd kld full` | 无偏置、空间与角度、不同相似度、完整解码器 |
| S5 | `s5-a s5-b s5-c s5-d` | 空间乘法、无额外加权的 FFT、固定选择、高频选择 |
| S6 | `s6-a s6-b s6-c s6-d` | A/B 与 C/D 分别比较同宽度和重复次数下的骨干块 |

S5 和 S6 使用 VisDrone。S5 C 固定随机种子 4759643，在维持共轭对和选中数量的条件下置换频率位置。D 的频率阈值为每个特征采样点 0.3 周期。S6 A/B 的宽度为 64/128/256/512，C/D 为 128/256/384/384。S5 D、S6 A、S6 D 分别对应 full、baseline、rxfa。本次提供的解码器对照不含仅使用空间关系的独立训练入口，也未包含第三方检测器的训练工程。

S7 使用各个种子的 full 权重，固定模型，在关系投影前逐组将输入乘以 0.5。对照组直接使用上节未经扰动的评估记录。

```bash
for group in spatial angle similarity; do
  for seed in 0 1 2; do
    run="runs/visdrone/full/seed$seed"
    python evaluate.py --dataset visdrone --root datasets/VisDrone2019 \
      --weights "$run/fit/weights/best.pt" --halve "$group" \
      --output "$run/half-$group" --device 0
  done
  python summarize.py runs/visdrone/full/seed{0,1,2}/half-"$group"/metrics.json
done
```

## 6. 推理、计算量与延迟

```bash
W=runs/visdrone/full/seed0/fit/weights/best.pt
python detect.py --weights "$W" --source datasets/VisDrone2019/images/test \
  --device 0 --conf 0.25 --output runs/visdrone-pred
python profile_table5_complexity.py --nc 10 --imgsz 640
python profile_table7_params.py --nc 10
for b in 1 4; do
  python benchmark.py --weights "$W" --batch "$b" --device cuda:0 --warmup 100 --runs 1000
done
```

`--source` 可以是单图、目录或视频。`--conf` 只控制推理显示与保存。两个统计脚本无需权重，AI-TOD 和 CODrone 的类别数分别为 8、12。复杂度统计使用未融合模型，按一次乘加两次浮点运算计算，THOP 可能漏计自定义算子。

测速使用融合后的 FP32 模型，从已调整尺寸的 CPU uint8 张量开始，计入设备传输、归一化、前向计算和框与分数提取，每次迭代同步。读取、解码、缩放和绘制均在计时范围之外。`ms_batch` 表示整批延迟，`fps = batch × 1000 / ms_batch`。比较不同模型时固定设备、批量、分辨率和计时边界。该脚本不提供单个模块的时间分解。

## 7. 常见问题

- 找不到自定义层时，检查 `ultralytics.__file__`，确保从项目根目录运行。检查点含 Python 对象，只加载自己训练或来源可信的文件。
- 若出现显存不足，先检查其他进程。调试时可降低批量，正式比较时统一批量并记录实际设置。数据加载失败时先尝试 `--workers 0`。
- 若类别顺序不符，请检查数据转换映射与训练时使用的 `--dataset`。切换数据集需重新训练相应分类头。
- 本指南提供重复运行和核对指标的流程。硬件、依赖版本、随机算子和标注转换均可能影响最终数值。
