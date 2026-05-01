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
- `task.id` 是当前任务名；视频素材放在 `Asset/<task.id>/`
- 新视频放进 `Asset/<task.id>/` 后，运行 pipeline 会自动补到 `videos`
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

备份目录：`Runs/<task.id>/yolo_label_backups/`

6. 分阶段执行

```bash
python Src/pipeline.py --config Src/config.yaml extract_frames
python Src/pipeline.py --config Src/config.yaml sam2_label
python Src/pipeline.py --config Src/config.yaml mask_to_yolo
python Src/pipeline.py --config Src/config.yaml train_yolov8
python Src/pipeline.py --config Src/config.yaml export_onnx
```

7. 新增视频到当前 task

新增数据默认加入当前 `task.id`：

1. 把新视频放到 `Asset/<task.id>/new_video.mp4`
2. 运行任意 pipeline 命令，系统会自动扫描并补到 `videos`
3. 用 `prompt_gui` 给新视频添加提示框
4. 运行 `run_all` 或分阶段运行

自动生成规则：`video_id` 默认使用视频文件名去掉后缀，例如 `new_video.mp4` 会生成 `video_id: new_video`、`video_file: new_video.mp4`、`prompts: []`。

`extract_frames.skip_existing: true` 和 `sam2_label.skip_existing: true` 会跳过已经完成的旧视频，只处理新增 video_id。`mask_to_yolo` 会从所有 SAM2 标注重建当前 task 的 YOLO 数据集，图片默认使用 hardlink，减少重复占用。

如果某个旧视频需要重抽帧或重标，删除它对应的输出目录后重跑：

```bash
rm -rf Dataset/<task.id>/raw_frames/<video_id>
rm -rf Dataset/<task.id>/annotations_sam2/<video_id>
```

8. 同一 task 下做不同训练实验

训练默认使用当前 task 的 `Dataset/<task.id>/yolo/data.yaml`。同一 task 下想试不同训练参数，只改 `train_yolov8.name` 和训练参数即可：

```yaml
train_yolov8:
  train_mode: fresh
  model: yolov8n.pt
  epochs: 50
  imgsz: 640
  batch: 16
  workers: 2
  device: auto
  name: train_task1_exp_lr
```

然后直接训练：

```bash
python Src/pipeline.py --config Src/config.yaml train_yolov8
```

继续训练有三种模式：
- `fresh`：从 `model` 开新训练。
- `finetune`：`model` 指向已有 `best.pt`，开一个新的训练实验。
- `resume`：从当前 task 的 `Runs/<task.id>/<name>/weights/last.pt` 恢复同一次训练。

训练中断后继续同一次训练：

```yaml
train_yolov8:
  train_mode: resume
  name: train_task1
  workers: 2
```

如果训练偶发卡在验证阶段，优先把 `workers` 降到 `2` 或 `0` 后再 `resume`。`0` 最稳，但读取数据会慢一些。

新增视频并重新生成 YOLO 数据集后，从旧模型继续微调：

```yaml
train_yolov8:
  train_mode: finetune
  model: Runs/task_1/train_task1/weights/best.pt
  name: train_task1_finetune_v2
```

只有需要重新抽帧、重新SAM2标注或重新生成YOLO数据集时，才运行前面的 `extract_frames` / `sam2_label` / `mask_to_yolo`。

9. 一键执行

```bash
python Src/pipeline.py --config Src/config.yaml run_all
```

10. 摄像头运行模型

YOLO原生 `.pt`：

```bash
python3 Src/camera_infer.py --model Runs/task_2/train_task2/weights/best.pt --mode yolo
```

ONNX：

```bash
python Src/pipeline.py --config Src/config.yaml export_onnx
python3 Src/camera_infer.py --model Runs/task_2/train_task2/weights/best.onnx --mode onnx
```

`.pt` 要配 `--mode yolo`，`.onnx` 要配 `--mode onnx`。不写 `--mode` 时会按模型后缀自动判断。摄像头、分辨率、帧率、曝光、白平衡等参数也可以命令行覆盖，例如：

```bash
python3 Src/camera_infer.py --model Runs/task_2/train_task2/weights/best.pt --device /dev/video2 --width 1920 --height 1080 --fps 30 --conf 0.6
```

也可以直接修改 `Src/camera_infer.py` 顶部的 `DEFAULT_CONFIG` 作为默认值。

## 输出
- 原始视频：`Asset/<task.id>/`
- 抽帧：`Dataset/<task.id>/raw_frames/<video_id>/`
- SAM2标注：`Dataset/<task.id>/annotations_sam2/<video_id>/`
- YOLO数据集：`Dataset/<task.id>/yolo/`
- 训练输出：`Runs/<task.id>/<train_name>/`
- 管线报告：`Runs/<task.id>/pipeline_report.json`

## 目录约定
- `Asset/<task.id>/`：放原始视频素材。
- `Dataset/<task.id>/`：放抽帧、SAM2标注、YOLO数据集。
- `Runs/<task.id>/`：放训练结果、导出模型、报告、label备份。
- `ThirdParty/`：放SAM2等第三方源码或模型依赖。

这些目录会保留 `.gitkeep` 占位文件，但目录内的真实素材、数据集、训练结果、模型权重不会提交到git。

## 说明
- 默认 `fallback` 模式用于先跑通流程，会将首帧框复用到后续帧，仅用于联调。
- 真实标注请切换到 `sam2` 模式并正确配置SAM2模型。
- `device=auto` 会自动检测CUDA可用性：有GPU用GPU，无GPU自动回落CPU。
