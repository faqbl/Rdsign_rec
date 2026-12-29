# 最小复现代码包说明（Scene-Text Flywheel Scheme B）

本压缩包仅包含**最小可复现源码、核心脚本、配置、单元测试、架构文档及最终模型权重**，已剔除：
- 所有原始/版本化数据集与缓存图像（`data/`）
- 所有历史中间轮次权重（`v0`、`v1`、`v2`）与中间评估缓存
- 所有训练曲线图片、日志与论文截图
- 含密钥的 `.env` 文件（仅提供 `.env.example`）
- `third_party/PaddleOCR` 与体积较大的识别基座权重 `PP-OCRv5_mobile_rec_pretrained.pdparams`（128 MB，按下方说明按需获取）

基线代码提交：`561077443036`

## 一、包内最终权重（位于 `runs/`）

| 路径 | 说明 | 体积 |
| :--- | :--- | :---: |
| `runs/final_v3/yolo_best.pt` | 最终 `v3` 轮微调 `YOLO11n-OBB` 检测权重 | ~5.4 MB |
| `runs/final_v3/ppocr_rec_infer/` | 最终 `v3` 轮微调 `PP-OCRv5_mobile_rec` 推理模型 | ~16.4 MB |
| `runs/optimized/v3-yolo-onnx-fp16/v3-yolo-onnx-fp16.onnx` | 推荐轻量化部署变体（`ONNX FP16`，GPU 纯检测 P50 `4.28 ms`） | ~5.2 MB |
| `yolo11n-obb.pt` | `YOLO11n-OBB` 初始预训练权重（便于离线重训） | ~5.5 MB |
| `runs/active_model.json` / `runs/model_registry.json` | 相对路径最小激活指针与注册表（默认指向 `v3`） | < 4 KB |

## 二、快速验证

### 1. 环境准备
推荐 Python 3.11 + Conda（或参考 `docker/` 与 `requirements-*.txt`）：
- 推理与前端：`ultralytics`、`paddlepaddle`、`paddleocr>=3.0`、`onnxruntime-gpu`（或 `onnxruntime`）、`gradio`、`fastapi`、`uvicorn`、`pillow`、`opencv-python`、`pyyaml`
- 复制并填写环境变量：
  ```bash
  cp .env.example .env
  ```

### 2. 运行全部单元测试（无需 GPU 与数据集）
```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

### 3. 直接用最终权重执行单图端到端推理
```python
from src.pipeline.e2e import SceneTextE2EPipeline

pipe = SceneTextE2EPipeline(
    yolo_model_path="runs/final_v3/yolo_best.pt",  # 或 runs/optimized/v3-yolo-onnx-fp16/v3-yolo-onnx-fp16.onnx
    ppocr_rec_model_name="PP-OCRv5_mobile_rec",
    ppocr_rec_model_dir="runs/final_v3/ppocr_rec_infer",
    device="cuda:0",  # 无 GPU 改为 "cpu"
)
pred = pipe.predict_image("path/to/your_image.jpg")
for r in pred.regions:
    print(r.label, r.text, r.det_score, r.rec_score)
```

### 4. 启动四端服务
- Label Studio (`:8083`)：`bash scripts/start_local_ls.sh`（按需修改脚本内 `LS_BIN` 为你的环境路径）
- ML Backend (`:9091`)：`bash scripts/start_local_ml_backend.sh`（按需修改 `PY_BIN`）
- Gradio 用户端 (`:7861`)：
  ```bash
  NO_PROXY=127.0.0.1,localhost DEVICE=cuda:0 GRADIO_SERVER_NAME=127.0.0.1 GRADIO_USER_PORT=7861 PYTHONPATH=. python app/user_app.py
  ```
- Gradio 管理端 (`:7862`)：
  ```bash
  NO_PROXY=127.0.0.1,localhost DEVICE=cuda:0 GRADIO_SERVER_NAME=127.0.0.1 GRADIO_ADMIN_PORT=7862 PYTHONPATH=. python app/admin_app.py
  ```

## 三、如需从头重训复现
1. 克隆 PaddleOCR 至 `third_party/PaddleOCR`（与 `configs/project.yaml` 路径一致），并下载 `PP-OCRv5_mobile_rec_pretrained.pdparams` 至 `runs/pretrain/`。
2. 自行准备 `Total-Text`（公开词级）与 `CTW1500`（行级）数据集，按 `README.md` 与 `src/ingest/convert.py` 导入并生成版本快照后运行 `scripts/run_final_exp_*.py`。
3. 架构说明、数据契约、门禁与现场演示流程见 `docs/architecture_and_defense.md`。
