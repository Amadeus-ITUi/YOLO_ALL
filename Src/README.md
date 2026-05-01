# YOLO_ALL Pipeline

## 目标
从视频自动生成 YOLOv8 检测数据集并训练/导出 ONNX：

`视频 -> SAM2自动标注 -> YOLO格式 -> YOLOv8训练 -> ONNX导出`

## 配置结构
- `Src/config/base.yaml`
  放公共默认参数，只放稳定配置。
- `Src/tasks/<task>/task.yaml`
  放任务自己的稳定配置，如 `classes`、训练参数覆写、导出参数覆写。
- `Src/tasks/<task>/state.yaml`
  放会被自动更新的运行状态，如 `videos`、`prompts`。

任务切换统一使用 `--task <task>`，数据与输出固定隔离到：
- `Asset/<task>/`
- `Dataset/<task>/`
- `Runs/<task>/`

`task.yaml` 不允许覆写 `extract_frames.output_root`、`sam2_label.output_root`、`mask_to_yolo.output_root`、`train_yolov8.project_dir`，避免不同任务串目录。

## 快速开始
1. 安装依赖

```bash
python3 -m pip install -r Src/requirements.txt
```

2. 创建新任务

```bash
python3 Src/pipeline.py init_task --task task_4 --classes circle triangle rectangle
```

这会创建：
- `Src/tasks/task_4/task.yaml`
- `Src/tasks/task_4/state.yaml`
- `Asset/task_4/`

3. 把视频放进 `Asset/<task>/`

例如：

```bash
cp your_video.mp4 Asset/task_4/
```

4. 运行任意 pipeline 命令，系统会自动把新视频补到 `Src/tasks/<task>/state.yaml`

## 常用命令
交互式框选提示：

```bash
python3 Src/pipeline.py --task task_2 prompt_gui
```

检查并修正 YOLO 数据集标注：

```bash
python3 Src/pipeline.py --task task_2 yolo_review_gui
```

批量清理 YOLO 标注：

```bash
python3 Src/pipeline.py --task task_3 clear_yolo_labels --all --dry-run
python3 Src/pipeline.py --task task_3 clear_yolo_labels --class-name food
python3 Src/pipeline.py --task task_3 clear_yolo_labels --class-id 0
```

分阶段执行：

```bash
python3 Src/pipeline.py --task task_2 extract_frames
python3 Src/pipeline.py --task task_2 sam2_label
python3 Src/pipeline.py --task task_2 mask_to_yolo
python3 Src/pipeline.py --task task_2 train_yolov8
python3 Src/pipeline.py --task task_2 export_onnx
```

一键执行：

```bash
python3 Src/pipeline.py --task task_3 run_all
```

## GUI 快捷键
`prompt_gui`：
- 鼠标左键拖拽：添加一个框
- `[` / `]`：切换当前类别
- `a` / `d`：上一帧 / 下一帧
- `w` / `s`：上一个视频 / 下一个视频
- `u`：撤销当前帧最后一个框
- `x`：清空当前帧所有框
- `Shift+S`：保存并退出
- `q`：退出（也会自动保存）

`yolo_review_gui`：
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

## 任务文件说明
`task.yaml` 适合维护：
- `classes`
- `train_yolov8.name`
- `train_yolov8.epochs`
- `train_yolov8.batch`
- `train_yolov8.workers`
- `train_yolov8.model`
- `export_onnx.train_name`

`state.yaml` 适合维护：
- `videos[*].video_id`
- `videos[*].video_file`
- `videos[*].start_sec`
- `videos[*].end_sec`
- `videos[*].prompts`

`prompt_gui` 和自动扫描只会写 `state.yaml`，不会改 `task.yaml`。

## 新增视频与重跑
新增视频：

1. 把新视频放到 `Asset/<task>/new_video.mp4`
2. 运行任意 pipeline 命令
3. 系统会自动补全 `state.yaml` 的 `videos`
4. 用 `prompt_gui` 给新视频添加提示框
5. 继续运行 `sam2_label`、`mask_to_yolo`、`train_yolov8`

自动生成规则：`video_id` 默认使用视频文件名去掉后缀，例如 `new_video.mp4` 会生成 `video_id: new_video`。

如果某个旧视频需要重抽帧或重标，删除对应输出目录后重跑：

```bash
rm -rf Dataset/<task>/raw_frames/<video_id>
rm -rf Dataset/<task>/annotations_sam2/<video_id>
```

## 训练实验
训练默认使用当前任务的 `Dataset/<task>/yolo/data.yaml`，输出写到 `Runs/<task>/<train_name>/`。

同一任务下想试不同训练实验，只改 `task.yaml` 里的训练参数，例如：

```yaml
train_yolov8:
  train_mode: fresh
  model: yolov8n.pt
  epochs: 50
  imgsz: 640
  batch: 16
  workers: 2
  device: auto
  name: train_task3_exp_lr
```

继续训练有三种模式：
- `fresh`：从 `model` 开新训练。
- `finetune`：`model` 指向已有 `best.pt`，开一个新的训练实验。
- `resume`：从当前任务的 `Runs/<task>/<name>/weights/last.pt` 恢复同一次训练。

新增视频并重新生成 YOLO 数据集后，从旧模型继续微调：

```yaml
train_yolov8:
  train_mode: finetune
  model: Runs/task_3/train_task2/weights/best.pt
  name: train_task3_finetune_v2
```

## 摄像头运行模型
YOLO 原生 `.pt`：

```bash
python3 Src/camera_infer.py --model Runs/task_3/train_task2/weights/best.pt --mode yolo
```

ONNX：

```bash
python3 Src/pipeline.py --task task_2 export_onnx
python3 Src/camera_infer.py --model Runs/task_2/train_task2/weights/best.onnx --mode onnx
```

`.pt` 要配 `--mode yolo`，`.onnx` 要配 `--mode onnx`。不写 `--mode` 时会按模型后缀自动判断。

## 输出
- 原始视频：`Asset/<task>/`
- 抽帧：`Dataset/<task>/raw_frames/<video_id>/`
- SAM2标注：`Dataset/<task>/annotations_sam2/<video_id>/`
- YOLO数据集：`Dataset/<task>/yolo/`
- 训练输出：`Runs/<task>/<train_name>/`
- 管线报告：`Runs/<task>/pipeline_report.json`

## 说明
- 默认 `fallback` 模式用于先跑通流程，会将首帧框复用到后续帧，仅用于联调。
- 真实标注请切换到 `sam2` 模式并正确配置 SAM2 模型。
- `device=auto` 会自动检测 CUDA 可用性：有 GPU 用 GPU，无 GPU 自动回落 CPU。
