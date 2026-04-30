# YOLO_ALL Pipeline

## 目标
从视频自动生成YOLOv8检测数据集并训练/导出ONNX：

`视频 -> SAM2自动标注 -> YOLO格式 -> YOLOv8训练 -> ONNX导出`

## 快速开始
1. 安装依赖

```bash
python3 -m pip install -r Src/requirements.txt
```

2. 修改 `Src/config.yaml`
- 推荐先用交互界面生成 `videos[*].prompts`
- 若启用SAM2：设置 `sam2_label.sam2.impl: sam2` 并填写 `model_cfg/checkpoint`
- CPU机器建议：`train_yolov8.device: cpu`；迁移到GPU机器可改为 `auto` 或 `0`

3. 交互式框选提示（支持多类同画面）

```bash
python3 Src/pipeline.py --config Src/config.yaml prompt_gui
```

快捷键：
- 鼠标左键拖拽：添加一个框
- `[` / `]`：切换当前类别
- `a` / `d`：上一帧 / 下一帧
- `w` / `s`：上一个视频 / 下一个视频
- `u`：撤销当前帧最后一个框
- `x`：清空当前帧所有框
- `Shift+S`：保存并退出
- `q`：退出（也会自动保存）

4. 检查并修正 YOLO 数据集标注

```bash
python3 Src/pipeline.py --config Src/config.yaml yolo_review_gui
```

快捷键：
- `a` / `d`：上一张 / 下一张
- 鼠标拖拽空白处：新建框
- 鼠标点击框：选中框
- 拖动已选框：移动框
- 拖动已选框角点/边中点：缩放框
- `[` / `]`：切换当前类别；若有选中框则同时修改该框类别
- `x`：删除当前选中框
- `c`：清空当前图片全部框
- `Shift+S`：保存
- `q`：退出（也会自动保存）

5. 批量清理 YOLO 标注

先只统计，不写入：

```bash
python3 Src/pipeline.py --config Src/config.yaml clear_yolo_labels --all --dry-run
```

删除全部标注（会先备份受影响的label文件）：

```bash
python3 Src/pipeline.py --config Src/config.yaml clear_yolo_labels --all
```

只删除某一类：

```bash
python3 Src/pipeline.py --config Src/config.yaml clear_yolo_labels --class-name food
python3 Src/pipeline.py --config Src/config.yaml clear_yolo_labels --class-id 0
```

备份目录：`Runs/task_1/yolo_label_backups/`

6. 分阶段执行

```bash
python Src/pipeline.py --config Src/config.yaml extract_frames
python Src/pipeline.py --config Src/config.yaml sam2_label
python Src/pipeline.py --config Src/config.yaml mask_to_yolo
python Src/pipeline.py --config Src/config.yaml train_yolov8
python Src/pipeline.py --config Src/config.yaml export_onnx
```

7. 复用同一YOLO数据集做不同训练任务

`train_yolov8.data_yaml` 可以直接指向已有YOLO数据集，不需要重新复制图片或重新生成数据集。不同任务只改训练输出目录和训练参数即可：

```yaml
train_yolov8:
  data_yaml: Dataset/task_1/yolo/data.yaml
  model: yolov8n.pt
  epochs: 50
  imgsz: 640
  batch: 16
  device: auto
  project_dir: Runs/task_1_exp_lr
  name: train_task1_exp_lr
```

然后直接训练：

```bash
python Src/pipeline.py --config Src/config.yaml train_yolov8
```

只有需要重新抽帧、重新SAM2标注或重新生成YOLO数据集时，才运行前面的 `extract_frames` / `sam2_label` / `mask_to_yolo`。

8. 一键执行

```bash
python Src/pipeline.py --config Src/config.yaml run_all
```

9. 摄像头运行模型

YOLO原生 `.pt`：

```bash
python3 Src/camera_infer.py --model Runs/task_1/train_task1/weights/best.pt --mode yolo
```

ONNX：

```bash
python Src/pipeline.py --config Src/config.yaml export_onnx
python3 Src/camera_infer.py --model Runs/task_1/train_task1/weights/best.onnx --mode onnx
```

不写 `--mode` 时会按模型后缀自动判断。摄像头、分辨率、帧率、曝光、白平衡等参数也可以命令行覆盖，例如：

```bash
python3 Src/camera_infer.py --model Runs/task_1/train_task1/weights/best.pt --device /dev/video2 --width 1920 --height 1080 --fps 30 --conf 0.25
```

也可以直接修改 `Src/camera_infer.py` 顶部的 `DEFAULT_CONFIG` 作为默认值。

## 输出
- 抽帧：`Dataset/task_1/raw_frames/<video_id>/`
- SAM2标注：`Dataset/task_1/annotations_sam2/<video_id>/`
- YOLO数据集：`Dataset/task_1/yolo/`
- 训练输出：`Runs/task_1/train_*`
- 管线报告：`Runs/task_1/pipeline_report.json`

## 目录约定
- `Asset/task_1/`：放原始视频素材。
- `Dataset/task_1/`：放抽帧、SAM2标注、YOLO数据集。
- `Runs/task_1/`：放训练结果、导出模型、报告、label备份。
- `ThirdParty/`：放SAM2等第三方源码或模型依赖。

这些目录会保留 `.gitkeep` 占位文件，但目录内的真实素材、数据集、训练结果、模型权重不会提交到git。

## 说明
- 默认 `fallback` 模式用于先跑通流程，会将首帧框复用到后续帧，仅用于联调。
- 真实标注请切换到 `sam2` 模式并正确配置SAM2模型。
- `device=auto` 会自动检测CUDA可用性：有GPU用GPU，无GPU自动回落CPU。
