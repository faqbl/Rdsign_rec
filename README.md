# 方案 B：自然场景路牌店招数据闭环（YOLO-OBB + PP-OCRv5 + Label Studio）

面向自然场景文字识别与理解的数据飞轮工程脚手架，基于 **Docker** 部署 **Label Studio + ML Backend**，采用 **YOLO-OBB（旋转框检测/标注）→ 透视矫正裁剪 → PP-OCRv5_mobile_rec（文字识别）** 端到端链路，支持 **冷启动 → 主动学习回流 → 预标注校对 → 增量微调 → 冻结评测集回归** 至少 3 轮可度量、可复现进化。

## 资源适配说明

- 针对 **8 GB 显存** + **约 23 GB 可用磁盘**：默认采用 **小规模多源数据集** 与 **轻量模型**（`yolo11n-obb` + `PP-OCRv5_mobile_rec`），数据目录通过软链复用图片，不重复拷贝。
- 本机检测仅安装 `docker` CLI（未安装 `docker compose` 插件和 `nvidia-container-toolkit`），因此除标准 `docker-compose.yml` 外，还提供 **纯 Docker 命令脚本** `scripts/docker_up.sh`（默认 CPU 推理开箱可用；装好 GPU toolkit 后加 `--gpu`）。

## 目录结构

```text
configs/
  project.yaml                # 全局配置、瘦身切分、模型参数、评测开关
  active_learning.yaml        # 联合不确定度权重、伪标签门槛、pHash 去重
  paddleocr/                  # PP-OCRv5_mobile_rec 微调配置模板
docker/
  Dockerfile.ml_backend       # Label Studio 预标注服务镜像（CPU 轻量化）
  Dockerfile.trainer          # 训练与评测镜像（支持 USE_CUDA=1）
labelstudio/
  labeling_config.xml         # PolygonLabels + perRegion TextArea + 质检标签
  ml_backend/                 # LabelStudioMLBase 封装（热重载 runs/active_model.json）
src/
  common.py                   # Canonical Schema、SHA-256 校验、防泄漏断言、几何与指标
  ingest/                     # ICDAR15 / RCTW-17 / CTW1500 XML / PaddleOCR 格式导入 + 冻结切分 + 烟测合成器
  ls_bridge/                  # Canonical ↔ Label Studio JSON 双向转换、修正量统计、API 推送/拉取
  pipeline/                   # 端到端 YOLO-OBB + PP-OCRv5 推理引擎 + 多轮进化调度器 loop.py
  sampler/                    # 主动学习（联合不确定度 + 多样性去重 + 随机基线对照 + 伪标签分流）
  exporters/                  # 导出 YOLO-OBB 与 PaddleOCR 识别裁剪数据集（强制防泄漏）
  train/                      # YOLO-OBB 与 PP-OCRv5_mobile_rec 可复现微调脚本
  eval/                       # 统一离线评测（Det Hmean / Rec Acc & 1-NED / E2E F1）+ 报告/曲线
  registry/                   # 模型版本注册表（进化轮次 + ONNX/FP16/INT8/剪枝 + 多步回退）
  optimize/                   # YOLO-OBB 轻量化导出工具（ONNX / FP16 / INT8 动态量化 / L1 剪枝）
  feedback/                   # 用户反馈与异常样本回流队列（JSONL + LS 任务 JSON + 实时统计）
app/
  ui_shared.py                # 共享推理热加载、画框渲染与配置
  user_app.py                 # Gradio 用户端（独立端口：仅保留识别与反馈栏，无队列统计）
  admin_app.py                # Gradio 管理端（独立端口：模型切换/回退、轻量化导出、反馈队列监控）
scripts/
  docker_up.sh / docker_down.sh / run_rounds.sh
tests/
  test_flywheel.py / test_ui_registry_feedback.py
```

## 快速上手

### 1. 准备数据集（二选一）

**A. 先做零下载管道烟测（仅用于验证闭环链路，不可作为真实基准结果）**
```bash
PYTHONPATH=. python3 -m src.ingest.generate_synthetic --n-clean 40 --n-hard 40
PYTHONPATH=. python3 -m src.ingest.freeze_split --cold-start-size 20
```

**B. 接入小规模真实公开数据集（推荐）**
- `ICDAR 2015`（~0.3 GB）：放入 `data/raw/icdar2015/`
  ```bash
  PYTHONPATH=. python3 -m src.ingest.convert --format icdar --domain icdar2015 \
    --images data/raw/icdar2015/train_images --labels data/raw/icdar2015/train_gt --append-all
  ```
- `CTW1500`（~1.0 GB，中英弯曲长文本）：放入 `data/raw/ctw1500/`
  ```bash
  PYTHONPATH=. python3 -m src.ingest.convert --format ctw1500_xml --domain ctw1500 \
    --images data/raw/ctw1500/train_images --labels data/raw/ctw1500/train_labels --append-all
  ```
- `RCTW-17` / `ArT` / `ReCTS` 子集（`--limit 600` 控制磁盘开销）：
  ```bash
  PYTHONPATH=. python3 -m src.ingest.convert --format rctw17 --domain rctw17 --limit 600 \
    --images data/raw/rctw17/images --labels data/raw/rctw17/gt --append-all
  ```
- `Total-Text`（约 **420 MB** 压缩包，最小且自带多边形 + 转写，覆盖水平/倾斜/弯曲多成像条件）：
  ```bash
  PYTHONPATH=. python3 -m src.ingest.convert --format paddle_det --domain total_text \
    --images data/raw/total_text/total_text/train --labels data/raw/total_text/total_text/train/train.txt --append-all
  PYTHONPATH=. python3 -m src.ingest.imaging_conditions --eval-size 120 --cold-start-size 80 --round-sizes 80 80 80
  ```
- 冻结独立评测集并切分冷启动/回流池（生成 `eval_frozen.jsonl` 与 SHA-256 锁定文件）：
  ```bash
  PYTHONPATH=. python3 -m src.ingest.freeze_split
  ```

### 2. Docker 启动 Label Studio、ML Backend 与 Gradio 前端

```bash
cp .env.example .env
# 可选：在 .env 中设置 ADMIN_PASSWORD 以保护 Gradio 管理员页面
# 无 docker compose 插件时直接用纯 Docker 脚本：
bash scripts/docker_up.sh
# 若已安装 docker compose：
# docker compose up -d --build
# 若已安装 nvidia-container-toolkit：
# bash scripts/docker_up.sh --gpu
```

服务端口：
- Label Studio 标注平台：`http://localhost:8080`
- ML Backend 预标注服务：`http://localhost:9090/health`
- Gradio 用户识别与反馈端：`http://localhost:7860`（仅识别与反馈）
- Gradio 管理员控制台：`http://localhost:7862`（版本切换/回退、轻量化、回流队列统计）

### 3. 轻量化版本导出与注册（ONNX / FP16 / INT8 / L1 剪枝）

```bash
PYTHONPATH=. python3 -m src.optimize.export_variants --source runs/.../yolo_best.pt --variant onnx --version-id r1-onnx
PYTHONPATH=. python3 -m src.optimize.export_variants --source runs/optimized/r1-onnx/r1-onnx.onnx --variant int8 --version-id r1-int8
PYTHONPATH=. python3 -m src.optimize.export_variants --source runs/.../yolo_best.pt --variant prune --prune-amount 0.2 --version-id r1-prune20
```
导出后会自动写入 `runs/model_registry.json`，管理员即可在 Gradio 管理页一键切换或回退，并与 `runs/active_model.json`（Label Studio ML Backend）保持同步。

### 4. Label Studio 标注成果沉淀为数据集版本快照

每轮标注完成后，可一键导出为 **YOLO-OBB + PaddleOCR Det/Rec** 可训练格式，并生成带 **来源构成（初始自采 / 公开数据 / 线上回流）**、**SHA-256 清单** 和 **单调增量防泄漏测试集** 的不可变版本快照（`data/versions/v{r}/`）：

```bash
# 从 Label Studio REST API 直接拉取并发布 v1（继承 v0 的测试集并增量追加新测试样本）
PYTHONPATH=. python3 -m src.ls_bridge.client publish-version \
  --version v1 --parent-version v0 --source-category online_reflow --notes "第1轮线上回流复核"

# 或基于本地导出的 Label Studio JSON / 规范化 JSONL 发布
bash scripts/publish_dataset_version.sh v0 "" data/manifests/pool_cold_start.jsonl public "冷启动公开数据"
bash scripts/publish_dataset_version.sh v1 v0 path/to/ls_export.json online_reflow "第1轮线上回流"
```
每个版本均在 `SNAPSHOT_REPORT.md` 与 `snapshot_manifest.json` 中固化 `train / val / test` 切分、来源占比、防泄漏校验结果，并在管理员端（`7862`）实时展示。

打开 `http://localhost:8080` 登录 → 在 `Account & Settings` 获取 API Token 写入 `.env` 的 `LABEL_STUDIO_API_KEY` → 重启 ML Backend 或直接执行：

```bash
PYTHONPATH=. python3 -m src.ls_bridge.client setup --api-key "$LABEL_STUDIO_API_KEY"
```

### 3. 运行 3 轮进化闭环

```bash
# 先跑 dry-run 验证 3 轮 Active vs Random 调度、防泄漏校验、Label Studio JSON 与报告生成
bash scripts/run_rounds.sh dry-run cpu 3 smoke_dryrun

# 真实训练与评测（建议在 trainer 容器或隔离 Python 3.11+ GPU 环境中执行）
# 若需真实微调 PP-OCRv5_mobile_rec，先克隆官方仓库：
#   git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR third_party/PaddleOCR
bash scripts/run_rounds.sh real 0 3 real_exp
```

输出产物：
- `runs/<run_tag>/<strategy>/round_{0..3}/ls_import.json`（可直接导入 Label Studio 校对）
- `runs/<run_tag>/<strategy>/round_{0..3}/metrics.json`（固定 `eval_frozen.jsonl` 指标）
- `reports/metrics.csv`、`reports/summary.md`、`reports/figures/evolution_curves.png`

### 4. 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```
