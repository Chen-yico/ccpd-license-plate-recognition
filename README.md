# 车牌识别检测智慧大屏

本项目完成大数据实训中的车牌识别检测系统设计与实现。数据来自开源 CCPD 2019 子集，流程包括数据清洗、数据增强、两套检测算法、CornerNet 角点矫正、CharCNN 字符识别、指标评估和智慧大屏展示。

## 环境

- Windows，Python 3.12
- 已安装 `requirements.txt` 中的依赖
- 本机需要黑体字体 `C:\Windows\Fonts\simhei.ttf`，用于在结果图上绘制中文车牌

## 运行

```bat
python scripts\prepare_dataset.py
python scripts\train_and_eval.py
run.bat
```

浏览器打开 http://127.0.0.1:8000

## 功能

1. 统计 CCPD 测试集上的车牌检测与识别结果，并可视化准确率、精确率、召回率、F1、训练时间和推理时间。
2. 对比 CCPD-Base 与模糊、倾斜、天气、旋转、远近、过曝、新能源等子集。
3. 支持上传图片、点选样本和摄像头实时识别。
4. 集成 YOLOv8n + CornerNet + CharCNN 与 HOG-SVM + CornerNet + CharCNN，可在同一张图上对比。

## 数据

原始图片放在 `data/ccpd_30k` 和 `data/ccpd_raw`。参考文献仓库 `CCPD-master` 提供划分文件和示例代码，图片来自 Hugging Face `zenitsu09/ccpd-subset-30k` 的 30000 张 CCPD 图片，并合并先前的 1000 张子集。清洗后保留 30031 张。当前训练、验证、测试使用全部分层结果，分别为 21023、3002、6006 张。完整 CCPD 可从 https://github.com/detectRecog/CCPD 获取。

预处理会在 `E:\lprdata` 建立目录联接，指向 `data/processed`，避免部分视觉库读取中文路径失败。

## 指标说明

- 检测准确率：IoU≥0.5 时成功检出车牌的图片比例。
- 端到端准确率：检出框 IoU≥0.5 且车牌字符串完全一致的图片比例。
- 精确率、召回率、F1 按单张图的车牌目标统计。
