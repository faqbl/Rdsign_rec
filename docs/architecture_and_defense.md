# 数据闭环架构设计、数据契约与答辩演示手册

> 对应项目：自然场景文档图像识别与理解（方案 B：路牌/店招）  
> 独立部署根目录：`/home/r/Projects/labelstudio/`（外部原始数据池 `/home/r/Projects/scene_text_datasets/` 严格物理隔离，不挂载、不直读）

---

## 一、系统闭环架构图与接口边界

```mermaid
flowchart TB
    subgraph EXT["外部原始数据池（不挂载/不直读）"]
        RAW["Total-Text (公开词级) + CTW1500 (自采/回流模拟)"]
    end

    subgraph SYS["独立部署系统 /home/r/Projects/labelstudio/"]
        subgraph SERVE["在线双端服务与模型热加载"]
            USER["用户端 Gradio :7861 (仅识别+反馈)"]
            ADMIN["管理端 Gradio :7862 (版本/训练/门禁/队列/暂存)"]
            ACT["激活指针 runs/active_model.json"]
            REG["模型注册表 runs/model_registry.json"]
        end

        subgraph FB["反馈回流与治理层"]
            DES["脱敏模块 src/feedback/desensitize.py"]
            Q["反馈队列 data/feedback_queue/queue.jsonl (SHA-256去重+P0/P1/P2)"]
            SNAP_FB["原图+预测快照 images/ + ls_tasks/*.json"]
        end

        subgraph DATA["数据资产层"]
            STG["暂存区 data/staging/buffer/ (train/public/test)"]
            VER["不可变版本快照 data/versions/v0..v3/ (YOLO+PP-OCR+SHA256)"]
        end

        subgraph TRAIN["训练/评测/轻量化层"]
            JR["后台训练器 src/train/job_runner.py (YOLO11n-OBB + PP-OCRv5_mobile_rec)"]
            EVAL["锁定集评测器 src/eval/evaluator.py + 准入门禁"]
            OPT["轻量化导出 src/optimize/export_variants.py (ONNX FP16/INT8/剪枝)"]
            AL["主动选样器 src/sampler/active_learning.py"]
        end
    end

    subgraph LS_EXT["外部标注服务（仅经公开 API / 预测协议交互）"]
        LS["Label Studio :8083 (REST API /api/tasks, /export, /ml)"]
        MLB["ML Backend :9091 (/health, /setup, /predict)"]
    end

    RAW -. "显式人工/脚本移入" .-> STG
    USER -- "上传图->推理" --> ACT
    USER -- "反馈(判定/错误类型/改正文本)" --> DES
    DES --> Q
    Q --> SNAP_FB
    ADMIN -- "实时监控/按优先级同步" --> Q
    Q -- "REST POST /api/tasks" --> LS
    LS -- "HTTP POST /predict" --> MLB
    MLB -- "监听 hash 热加载" --> ACT
    LS -- "REST GET /export?exportType=JSON" --> STG
    STG -- "拉取划分+合并公开+发布并清空" --> VER
    VER -- "train/val + 锁定test" --> JR
    JR -- "metrics + delta + gate" --> EVAL
    EVAL -- "注册三元组" --> REG
    REG -- "导出ONNX/FP16/INT8" --> OPT
    OPT --> REG
    ADMIN -- "门禁校验+切换/回退" --> REG
    REG -- "更新指针" --> ACT
    VER -. "候选池评分选样" .-> AL
    AL -. "优先送标" .-> LS
```

### 服务与接口边界一览

| 服务 / 组件 | 端口 / 路径 | 协议与边界 | 关键输入 → 输出 |
| :--- | :--- | :--- | :--- |
| **Label Studio（外部服务）** | `:8083` | 仅经 REST API 交互（`Token` 鉴权，见 `src/ls_bridge/client.py`）；**不直连其 SQLite 数据库** | 任务 JSON（含 `data` 与 `predictions`）→ 人工复核后的 `annotations` JSON 导出 |
| **ML Backend（预测后端）** | `:9091` | Label Studio ML 协议：`GET /health`、`POST /setup`、`POST /predict`；按 `active_model.json` SHA 变化自动热加载 | 待标图像路径 → `PolygonLabels` + `TextArea` 预标注草稿 |
| **Gradio 用户端** | `:7861` | HTTP Web UI；职责最小化（**无队列统计、无模型切换、无管理入口**） | 上传图像 → 检测框+识别文本；反馈提交 → `FeedbackQueue.enqueue()` |
| **Gradio 管理端** | `:7862` | 独立端口 Web UI（支持 `ADMIN_PASSWORD` 口令校验） | 数据拉取/发布、训练测评、轻量化导出、准入校验切换/回退、优先级同步 LS |
| **外部数据集池** | `/home/r/Projects/scene_text_datasets/` | 物理隔离，任何服务与容器均不挂载 | 仅在明确导入步骤中物理拷贝子集进入 `data/staging/` |

---

## 二、核心数据契约与“三元组”可复现保障

任一历史模型均可由 **`数据集版本 (dataset_version) + 训练配置 (train_config_sha256) + 代码版本 (code_version)`** 三元组精确溯源与复现：

| 资产对象 | 存储路径 | 核心契约字段 | 作用 |
| :--- | :--- | :--- | :--- |
| **数据集版本快照** | `data/versions/<ver>/snapshot_manifest.json` | `version`, `parent_version`, `created_at`, `seed`, `val_ratio`, `total_images`, `delta_new_count`, `delta_test_count`, `prev_test_preserved_count`, `leakage_verified`, `source_composition`（`initial_self` / `public` / `online_reflow`）, `splits.{train,val,test}`, `trainable_paths`, `sha256_manifest`, `code_version`, `pii_audit` | 保证测试集单调递增不泄漏、来源构成可审计、文件未被篡改 |
| **模型版本条目** | `runs/model_registry.json` | `version_id`, `det_version_id`, `rec_version_id`, `family`, `backend`, `yolo_model_path`, `ppocr_rec_model_dir`, `size_mb`, `sparsity_pct`, `metrics`, `eval_manifest`, **`dataset_version`**, **`train_config_sha256`**, **`code_version`**, `created_at` | 支持独立检测×识别自由组合、进化轮次与轻量化变体统一管理 |
| **部署激活指针** | `runs/active_model.json` | `model_version`, `family`, `backend`, `yolo_model_path`, `ppocr_rec_model_name`, `ppocr_rec_model_dir`, `dataset_version`, `code_version`, `switched_at` | 解耦训练与服务；用户端与 `9091` 预测后端监听变更自动热加载 |
| **反馈回流记录** | `data/feedback_queue/queue.jsonl` | `feedback_id`, `created_at`, `last_reported_at`, `image_path`, `width`, `height`, `sha256`, `model_version`, `verdict`, `error_types`, `corrected_text`, `note`, `num_regions`, **`priority`**, **`priority_score`**, **`report_count`**, `deduplicated`, `desensitization`, `ls_status`, `ls_task_path`, `ls_task_id` | 原图与预测快照成对归档，支持去重、优先级调度与敏感字段审计 |
| **上线准入校验记录** | `runs/jobs/<run_id>/delta_vs_active.json` | `baseline_version`, `eval_manifest`, `same_testset`, `delta`, **`promotion_gate.{passed,checks,reasons}`**, `candidate_by_domain`, `baseline_by_domain`, `delta_by_domain` | 强制同集对比，阻断退化模型误上线 |

---

## 三、异常反馈回流完整链路（含去重、优先级与脱敏）

1. **产生与快照留存**：用户在 `:7861` 识别图像后若勾选“有误”并提交，`pred_state` 会携带当时线上 `model_version` 与全部检测框/文本 `regions`；`FeedbackQueue.enqueue()` 将原图物理拷贝至 `data/feedback_queue/images/<fid>.jpg`（保留原图 `sha256`），同时生成包含当时 `predictions` 快照的 `ls_tasks/<fid>.json`。
2. **敏感信息脱敏**：提交的自由文本（`corrected_text`、`note`）经 `src/feedback/desensitize.py` 正则脱敏（掩码中国大陆手机号、身份证号、邮箱、16–19 位银行卡号），命中统计写入 `desensitization.hit_counts`；图像级预留 `blur_boxes_on_image()` 高斯模糊钩子，用于线上真实场景接人脸/车牌检测器后打码。
   - *适用范围说明*：当前 `Total-Text` / `CTW1500` 为公开学术街景路牌数据，不含真实个人身份记录；快照发布时自动执行 `pii_audit` 扫描留档。
3. **重复上报去重**：在 `incorrect`（重标注队列）内按原图 `sha256` 查重。若命中已有异常记录，则**不新建重复图片与任务**，而是合并 `error_types`、累加 `report_count`、追加新改正文本/备注并记录 `last_reported_at`，同时返回 `deduplicated=True`。
4. **优先级调度**：由 `compute_feedback_priority()` 按“错误严重度权重（`missed_box=2.0`, `text_error=1.8`, `geom_error=1.5`, `box_shift=1.2`, `false_positive=1.0`）+ 模型低置信度惩罚（零框异常 `+1.5`）+ 重复上报加权（每次 `+1.5`）”计算 `priority_score`，分层为：
   - **`P0`**：`report_count >= 2` 或 `priority_score >= 5.0`（最优先推入 Label Studio 与人工复核）
   - **`P1`**：`priority_score >= 2.5` 或含 `missed_box` / `text_error`
   - **`P2`**：其余轻度异常（如高置信度轻微误检）
5. **同步与闭环**：`sync_pending_to_ls()` 按 `P0 → P1 → P2` 及分数降序经 Label Studio REST API 批量推送任务，状态由 `pending_review` 更新为 `synced_to_ls` 并回填 `ls_task_id`。

---

## 四、上线准入校验、流量切换与回滚路径

1. **自动同集评估**：`job_runner.py` 在训练完成后自动检测当前活跃模型是否在**同一 `eval_manifest`** 上评测；若不一致，自动重跑基线（Stage 3b），杜绝跨测试集误判。
2. **指标准入门禁（`evaluate_promotion_gate`）**：默认阈值：
   - `same_testset == True`
   - `Δ mAP@0.5 >= -0.0100`
   - `Δ E2E F1 >= -0.0100`
   - `P50 时延倍率 <= 1.25×`
   - 管理端切换版本默认启用 `enforce_gate=True`，未通过直接拦截并列出失败原因；仅在显式勾选 **“强制上线（跳过指标准入校验）”** 时允许灰测/实验切换。
3. **热加载流量切换**：校验通过后，原子更新 `runs/model_registry.json`（旧版本压入最多 20 步的 `previous_version_stack`）与 `runs/active_model.json`；用户端（`:7861`）和 ML Backend（`:9091`）在下一次请求时检测文件变更自动重载，**零停机切换**。
4. **一键回滚**：管理端点击“一键回退至上一端到端版本”弹出历史栈顶版本并重写 `active_model.json`，即刻恢复线上服务与预标注后端。

---

## 五、关键设计论证与替代方案对比

| 设计维度 | 本项目选型 | 备选方案 | 选型依据（论证） |
| :--- | :--- | :--- | :--- |
| **标注平台集成** | 外部独立 LS 服务 + REST API + `:9091` Predict 协议 | 内嵌标注工具或直读 LS 数据库 | 解耦标注平台升级与权限边界，符合工程契约；替换标注平台时只需更换 `ls_bridge` |
| **检测模型** | `YOLO11n-OBB`（`5.35 MB`）并支持与 `PP-OCRv6_medium_det` 自由组合 | 纯 `DBNet`/`PP-OCRv6_det`（`59.4 MB`）或 HBB `YOLO` | 旋转框贴合倾斜路牌，体积仅 `1/11`、词级强（`0.6139 vs 0.2890`）；双检测器注册表同时保留行级 `PP-OCRv6_det`（`0.7359`）应对业务分化 |
| **服务切换方式** | 共享指针文件 `active_model.json` + 请求级热加载 | K8s 蓝绿部署 / 多容器重启 | 单机 8GB 显存友好、毫秒级生效与回滚、零冗余进程；多机生产时可平滑替换为对象存储指针+健康探针 |
| **前端界面架构** | 双端口物理隔离（用户 `:7861` / 管理 `:7862`） | 单页多 Tab | 防止线上用户误触训练/回退/队列统计；满足最小权限原则 |
| **主动选样信号** | 任务对齐不确定性（训检测用 `u_det`，联合用 `U(x)`）+ `pHash` 去重 | 纯随机补样 / 固定 `U(x)` | 实验 B2 证实：固定 35 轮去早停噪声后，`active_detonly` 在目标域 `CTW36` 较随机均值 **`+4.89 pp Det Hmean`** |
| **轻量化路线** | **`ONNX FP16`**（`5.20 MB`，GPU `4.28 ms`） | `ONNX INT8` 动态 / 无微调 `L1` 剪枝 | 实验 C 实测：`INT8` 动态插入 `268` 个 `Memcpy` 节点致 GPU 慢至 `38.0 ms`；无恢复剪枝 `20%/40%` 精度塌陷 |
| **运行环境** | 本地 conda 隔离环境（提供等价 Dockerfiles） | 纯 Docker 容器 | 规避本机无 `nvidia-container-toolkit` 无法跑 GPU 的限制，同时保留 `docker-compose.yml` 与 `Dockerfile.*` 便于迁移 |

---

## 六、自采数据成像条件采集规范

面向路牌/店招冷启动与回流自采，按 4 维客观桶（见 [imaging_conditions.py](file:///home/r/Projects/labelstudio/src/ingest/imaging_conditions.py)）进行分层验收：

| 维度 | 分桶定义与阈值 | 覆盖要求 |
| :--- | :--- | :--- |
| **光照 (`brightness`)** | `lowlight`（灰度均值 `<85`）、`normal_light`（`85–170`）、`bright`（`>170`） | 至少覆盖三档，暗光/逆光合计建议 ≥ 25% |
| **清晰度 (`sharpness`)** | 拉普拉斯方差下 30% 分位为 `blur`，其余为 `sharp` | 包含运动模糊/失焦/远距离小字样本（≥ 25%） |
| **对比度 (`contrast`)** | 灰度标准差 `<45` 为 `low_contrast`，其余为 `high_contrast` | 覆盖低对比度/反光/褪色招牌 |
| **几何与背景 (`geometry`)** | `curved`（多边形点数 ≥ 6）、`vertical`（高宽比 ≥ 1.5）、`horizontal` | 覆盖街道杂乱背景、部分遮挡、中英文混排、透视倾斜与弧形文字 |
| **来源多样性** | `initial_self`（自采）+ `public`（公开）+ `online_reflow`（线上回流） | 严格物理隔离未入库数据池；发布前执行 SHA-256 精确去重与零泄漏校验 |

---

## 七、答辩讲解：一次完整迭代的系统行为与 3 分钟现场演示脚本

### 完整迭代主线（对照架构图讲解）
`v2` 线上运行 → `:7861` 用户上报异常图（留存快照+脱敏+去重+优先级分级）→ `:7862` 按 `P0→P2` 同步至 `:8083` Label Studio → `:9091` ML Backend 热加载 `v2` 生成预标注草稿 → 标注员仅改错（`15.7%` 修改率）→ `:7862` 拉取并划分训练/增量测试集，合并公开数据后发布 `v3` 快照并清空暂存区 → `job_runner` 联合微调 `YOLO-OBB` + `PP-OCRv5_mobile_rec` → 在锁定 `v3/test.jsonl` 同集重评 `v3` 与 `v2` 并执行准入门禁校验 → 写入三元组注册表，导出 `ONNX FP16` 变体，一键热切换并保留回退栈。

### 现场演示清单（双窗口联动）
> **演示前准备**：并排打开 **用户端** `http://127.0.0.1:7861/`、**管理端** `http://127.0.0.1:7862/`、**Label Studio** `http://127.0.0.1:8083/projects/1/data`。

1. **一次识别**：在 `:7861` 上传一张路牌测试图（避免选 `v3/test.jsonl` 内样本，可取外部未入库图片），点击“开始识别”，展示检测框、类别、识别文本与置信度。
2. **一次错误上报 + 统计联动**：勾选“有误”、选择错误类型（如 `missed_box`、`text_error`）、输入改正文本（可现场填一个示例手机号 `13800138000` 演示自动脱敏为 `[PHONE_REDACTED]`），点击“提交反馈”。在 `:7862` 点击“刷新待处理统计”，展示总数/优先级分布更新。
3. **一次去重验证**：在 `:7861` 对**同一张图**再次点“提交反馈”，展示返回“检测到重复异常图像（SHA-256 去重），已合并、累计上报 2 次、优先级升至 `P0`”。
4. **一次回流任务生成**：在 `:8083` Label Studio 刷新项目列表（若离线同步失败则在 `:7862` 点“一键同步待处理反馈至 Label Studio”），打开新增任务，展示原图、当时模型预测框快照与脱敏后的错误元数据。
5. **一次准入门禁与回滚演示**：在 `:7862` 尝试切换一个退化/剪枝版本（如 `v3-yolo-prune20`）展示门禁自动拦截；切换至 `v3-yolo-onnx-fp16`（或 `v3-joint-20261228_052807`），再点“一键回退”恢复原版本。

> **演示后清理提示**：记住刚生成的演示 `feedback_id` 与 Label Studio `task_id`；在 Label Studio 删除该演示任务，并在 `data/feedback_queue/queue.jsonl` 移除该演示末行及其 `images/<fid>.*`、`ls_tasks/<fid>.json`，避免污染正式队列统计。
