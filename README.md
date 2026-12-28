# 车牌识别检测智慧大屏

本项目使用 CCPD 数据集，对比 YOLOv8n 和 HOG-SVM 两套车牌检测算法。两者共用 CornerNet 角点矫正和识别模型。全量版用 PlateCNN 一次读出整块车牌，保留原来的 CharCNN 作为对照。

## 本次更新

**v1.1.0** 新增黄牌检测与识别、首字复核和 31 个省级简称均衡训练的整牌模型。已有 v1.0.0 的同学先关闭旧服务，在仓库目录执行 `git pull --ff-only origin main`，再双击 `run.bat`。启动脚本自动补齐缺失文件，保留已有权重。详见[更新说明](CHANGELOG.md)。

## 免训练启动（Windows）

1. 安装 [uv](https://docs.astral.sh/uv/)，拉取仓库或下载并解压源码。
2. 双击 `run.bat`。首次启动会创建 Python 3.12 环境、安装依赖并从 [GitHub Release](https://github.com/Chen-yico/ccpd-license-plate-recognition/releases/tag/v1.1.0) 下载约 31 MB 的预训练模型。已有完整模型会直接复用。
3. 等终端显示服务已启动，打开 [本地大屏](http://127.0.0.1:8000)，上传图片或使用摄像头。CPU 即可运行，无需显卡、训练集或重新训练。

如果自动下载失败，请将[模型压缩包](https://github.com/Chen-yico/ccpd-license-plate-recognition/releases/download/v1.1.0/ccpd-models-v1.1.0.zip)原样放到 `run.bat` 旁再启动，脚本会校验 SHA-256 并解压。权重包包含评估结果，不含 CCPD 原图，因此只有本机准备过数据集时才能点选样本和查看预处理示例。下方训练步骤仅供复现实验。

## 本地黄牌与省份均衡实验

v1.0.0 的权重包只提供基础模型。本地 `data/full/models` 中同时存在 `yellow_det.pt` 和 `yellow_ocr.pt` 时启用单排七位黄牌识别。新增 `province.pt` 后，在省份置信度不足时单独复核首字。未加载可选模型时仍可使用基础版。

保留全量训练的缓存和 `yellow` 原目录结构，在根目录用 PowerShell 执行以下命令。第一步使用 `yellow/yellow/det_train.txt` 和 `det_val.txt` 读取原图及四角标注，`yellow/CCPD_yellow` 仅作补充评估。复核首字的实验还需要全量预处理生成的 `crops.bin` 和 `meta.jsonl`。

```powershell
$py = ".venv-gpu\Scripts\python.exe"
& $py scripts/yellow_data.py
& $py scripts/train_yellow.py
& $py scripts/train_province.py
Copy-Item data/full/yellow/det/weights/best.pt data/full/models/yellow_det.pt
Copy-Item data/full/yellow/yellow_ocr.pt data/full/models/
Copy-Item data/full/balanced/province.pt data/full/models/
& $py scripts/eval_yellow.py
# 已有 eval_100k.py --baseline 生成的检测框时运行
& $py scripts/eval_province.py
```

重启服务后生效。黄牌验证集 298 块中整牌读对 230 块，补充集 212 块中读对 178 块。补充集含开发时查看过的示例，验证集用于选权重。两组仍分别有 15 和 17 个未匹配的预测框。原 CCPD 5,884 张固定检测框对照只切换省份复核，非皖牌整牌从 358/383 提升到 362/383，皖牌保持 5,246/5,501。大屏原 CCPD 总览沿用原始基线。

均衡训练集位于 `data/full/balanced`。用 NumPy 读取 `plates.npz`，其中 `images` 为 48×160 灰度车牌，黄牌已反色，`labels` 为省份索引，`provinces` 为索引表。每类 512 张，合计 5,320 张实拍裁剪、6,216 张实拍增强、4,336 张合成图。详见 `labels.csv` 与 `counts.json`。该数据仅供训练首字，合成号码不代表真实车辆。藏牌全部由合成图补齐。

## CLPR 省份均衡训练

本机扩展使用 `data/clpr_lmdb/train` 与 `data/clpr_lmdb/val` 下各一个 LMDB 文件。脚本只读打开文件，允许文件名包含空格。需先完成上文的全量训练、黄牌实验和原始检测框缓存。若另有 `data/CLPD/CLPD.csv` 和对应整车图片，会追加 CLPD 对照。

```powershell
$py = ".venv-gpu\Scripts\python.exe"
uv pip install --python $py lmdb==3.0.0
& $py scripts/prepare_clpr.py
& $py scripts/train_clpr.py
& $py scripts/eval_clpr.py
```

原始数据为 213,294 张训练图和 37,641 张验证图。仅保留字符表支持的七八位车牌，按车牌号分隔训练和评估，按缩放后灰度图去重。训练池共 175,606 张，每轮对每个省级简称无放回抽取 3,859 张，共 119,629 张。以 6,521 张开发图上各省整牌准确率的平均值选择权重。另留 28,485 张用于最终评估。

结果位于 `data/full/clpr`。其中 `counts.json` 是样本统计，`history.json` 是训练记录，`crops.json` 对比单独的整牌网络及融合结果，`scenes.json` 对比完整识别流程。裁剪图指标不含检测。整车测试复用相同的预测框，要求 IoU 至少 0.5 和整牌完全正确，漏检计错。

v1.1.0 已包含均衡权重。重新训练后，可将 `data/full/clpr/clpr.pt` 复制到 `data/full/models/clpr.pt` 并重启服务。模型在常规车牌与黄牌分支分别与原识别网络融合，保留原有角点模型、检测器和首字复核。

## 环境

- Windows，Python 3.12
- 安装 uv。项目虚拟环境位于 `.venv`。OpenCV 使用 4.x，以保留 HOGDescriptor。
- 本机需要黑体字体 `C:\Windows\Fonts\simhei.ttf`，用于在结果图上绘制中文车牌

## 本机演示

已经训练好模型时，双击 `run.bat`，浏览器打开 [本地大屏](http://127.0.0.1:8000)。关闭服务可在启动窗口按 Ctrl+C。摄像头需浏览器授权，画面只发给本地服务。

右上角显示模型是否就绪。点击下方的模糊、过曝过暗或标准样本后，切换「低照度与模糊增强」可在同一张图片上重试。选择「双算法对比」可并排查看两种检测结果。

完成全量评估后，`run.bat` 默认读取 `data/full` 下的模型和结果。要切回课堂小样本版，在 cmd 中执行 `set LPR_PROFILE=demo`，再执行 `run.bat`。切换前先关闭正在运行的服务。

## 复现课堂小样本版

Git 不包含数据和训练权重。先将 CCPD 原始 JPG 放入 `data/ccpd_30k` 或 `data/ccpd_raw`，保留文件名中的标注和场景后缀。第一次训练需要下载官方 `yolov8n.pt`，也可预先放到仓库根目录。

```bat
uv venv --python 3.12
uv pip install -r requirements-win.lock
.venv\Scripts\python.exe scripts\prepare_dataset.py
.venv\Scripts\python.exe scripts\train_and_eval.py --quick
run.bat
```

预处理会重建 `data/processed/yolo` 下的图片和标签。训练脚本会训练 YOLOv8n、CornerNet、CharCNN、HOG-SVM 并评估。课堂模式用 320 像素、4 轮 YOLO 训练，冻结前 10 层，CharCNN 训练 10 轮。去掉 `--quick` 可改用 416 像素、10 轮 YOLO 和 12 轮 CharCNN。两种模式都使用所放入的全部有效图片。只有数据划分、模型和参数均未改变时才使用 `--reuse` 复用训练阶段。更换权重或数据后请重启服务。

运行 `.venv\Scripts\python.exe -m unittest discover -s tests -v` 检查数据解析、增强和指标计算。

## 功能

1. 统计 CCPD 测试集上的车牌检测与识别结果，并可视化准确率、精确率、召回率、F1、训练时间和推理时间。
2. 对比 CCPD-Base 与模糊、倾斜、天气、旋转、远近、过曝、新能源等子集。
3. 支持上传图片、点选样本和摄像头实时识别。
4. 集成 YOLOv8n + CornerNet + CharCNN 与 HOG-SVM + CornerNet + CharCNN，可在同一张图上对比。

## 用 RTX 4060 复现全量实验

先保留小样本版的模型、划分和评估结果，用于复用检测器和对比。将 [CCPD-100K YOLO](https://huggingface.co/datasets/zenitsu09/ccpd-100k-yolo) 的 `CCPD-YOLO-100k.zip` 和 `ccpd_test_1k.zip` 放到 `data/downloads` 下，无需解压。以下命令在项目根目录用 PowerShell 运行。

```powershell
uv venv --python 3.12 .venv-gpu
$py = ".venv-gpu\Scripts\python.exe"
Get-Content requirements-win.lock | ForEach-Object { $_ -replace '^torch==.*$', 'torch==2.10.0+cu128' -replace '^torchvision==.*$', 'torchvision==0.25.0+cu128' } | uv pip install --python $py --index https://download.pytorch.org/whl/cu128 -r -
uv pip check --python $py
$env:YOLO_OFFLINE = "true"
& $py scripts/prepare_100k.py
& $py scripts/train_100k.py --limit 9000 --corners 10 --epochs 20 --batch 192
& $py scripts/train_100k.py --warm 9000 --batch 256 --corners 6 --epochs 12
& $py scripts/eval_100k.py --baseline
& $py scripts/eval_100k.py
```

预处理按原图内容去重，训练集只保留裁剪缓存。每轮多采样一次模糊、曝光异常或车牌灰度均值低于 55 的图片，并随机调整亮度、模糊程度和噪声。评估时先缓存旧模型的检测框，再用相同框比较两套矫正和识别模型。更换数据或检测器后需要重跑两条评估命令。大屏的增强开关只影响推理阶段。

## 小样本版数据

原实训报告使用 30,031 张清洗后图片，历史结果保留在 `data/results.json`。当前课堂演示取 [CCPD 子集](https://huggingface.co/datasets/zenitsu09/ccpd-subset-30k) 压缩包前 3,000 张原图，剔除 6 张重复图片与 46 张无效标注，训练、验证、测试分别为 2,063、295、590 张。训练集额外生成 2,063 张增强图。完整数据说明见 [CCPD](https://github.com/detectRecog/CCPD)。

本机模型和评估结果分别保存在 `data/processed/models`、`data/processed/results.json`。大屏优先展示本机结果，缺失时明确标注历史数据。预处理、训练均直接使用本项目目录。

### 小样本版独立对照

可将额外的原始图片放到 `data/processed/extra/CCPD2019`、`CCPD2020` 和 `difficulty` 三个子目录，运行 `.venv\Scripts\python.exe scripts\compare_samples.py`，然后刷新页面。本机两个年份各取 64 张预览图，困难组取上述压缩包第 3,001 至 6,000 张中的 Blur 和 DB 样本。按原图内容去重后分别统计。小样本仅用于课堂演示，不能推断整个年份的表现。

训练时对部分字符模拟低照度和水平拖影。推理时在车牌区域上检测暗光和低清晰度，尝试灰度拉伸、适度锐化和左右偏移切分，对原图与其他候选逐字符加权投票。置信度已够高时跳过重试。增强对照使用相同权重、相同检测框，单独测量推理开关的影响。实测主测试集多读对 8 张，额外曝光异常组多读对 2 张，额外模糊组少读对 2 张。详见实训报告第 10.4 节。

## 指标说明

- 检测准确率：IoU≥0.5 时成功检出车牌的图片比例。
- 端到端准确率：检出框 IoU≥0.5 且车牌字符串完全一致的图片比例。
- 精确率、召回率、F1 按单张图的车牌目标统计。
- 字符匹配率按 SequenceMatcher 匹配字符数除以标注长度计算，额外字符可能不扣分。主指标使用整牌准确率。
- 推理时间包含检测与识别，不包含网页传输和结果绘制。训练时长按模块累加，并行运行时与实际等待时间不同。
