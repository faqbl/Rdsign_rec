"""Admin-only Gradio console served on a separate port: versions, compression, rollback, and queue stats."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr

from app.ui_shared import (
    ACTIVE_META_PATH,
    FEEDBACK_QUEUE,
    REGISTRY_PATH,
    active_model_badge,
    make_blocks,
    reset_pipeline_cache,
)
from src.common import load_yaml
from src.eval.evaluator import compute_metric_delta, run_evaluation
from src.exporters.version_snapshot import list_version_rows
from src.optimize.export_variants import (
    export_yolo_onnx,
    prune_yolo_l1_unstructured,
    quantize_onnx_dynamic_int8,
)
from src.registry.model_registry import (
    compose_e2e_version,
    discover_local_models,
    get_version,
    list_registry_rows,
    load_registry,
    register_version,
    rollback_version,
    switch_active_version,
)
from src.staging.buffer import StagingBuffer
from src.train.job_runner import get_job_status, start_training_job

STAGING_BUFFER = StagingBuffer(REPO_ROOT)


def _check_admin_auth(password: str) -> bool:
    expected = os.getenv("ADMIN_PASSWORD", "")
    if not expected:
        return True
    return password == expected


def _render_queue_stats() -> tuple[str, list[list[Any]], list[list[Any]]]:
    stats = FEEDBACK_QUEUE.get_stats()
    summary_md = (
        f"### 待处理标注队列统计（实时持久化）\n"
        f"- **累计反馈总数**：`{stats['total']}`（去重合并：`{stats.get('duplicate_merges', 0)}`）  \n"
        f"- **待人工标注/复核**：**`{stats['pending_count']}`**（已同步 Label Studio：`{stats['synced_count']}`）  \n"
        f"- **优先级分布 (P0/P1/P2)**：`{stats.get('priority_counts', {})}`  \n"
        f"- **正确 / 有误**：`{stats['correct_count']}` / `{stats['incorrect_count']}`"
    )
    err_rows = [[k, v] for k, v in sorted(stats["error_type_counts"].items(), key=lambda x: x[1], reverse=True)]
    recent_rows = [
        [
            item.get("feedback_id", ""),
            item.get("priority", "-"),
            int(item.get("report_count", 1)),
            item.get("created_at", ""),
            item.get("model_version", ""),
            item.get("verdict", ""),
            ",".join(item.get("error_types", [])) or "-",
            item.get("ls_status", ""),
            item.get("corrected_text", "")[:40],
        ]
        for item in stats["recent"]
    ]
    return summary_md, err_rows, recent_rows


def _refresh_admin_view() -> tuple[list[list[Any]], Any, Any, Any, Any, str, str]:
    discover_local_models(REPO_ROOT / "runs", REGISTRY_PATH)
    reg = load_registry(REGISTRY_PATH)
    rows = list_registry_rows(REGISTRY_PATH)
    choices = [v["version_id"] for v in reg["versions"]]
    det_choices = [v["version_id"] for v in reg.get("det_versions", [])]
    rec_choices = [v["version_id"] for v in reg.get("rec_versions", [])]
    active_id = reg.get("active_version_id", choices[0] if choices else "")
    stack = reg.get("previous_version_stack", [])
    info = f"当前线上端到端版本：`{active_id}` | 可回退历史栈：`{stack if stack else '空'}`"
    return (
        rows,
        gr.update(choices=choices, value=active_id),
        gr.update(choices=choices, value=active_id),
        gr.update(choices=det_choices, value=det_choices[-1] if det_choices else None),
        gr.update(choices=rec_choices, value=rec_choices[-1] if rec_choices else None),
        info,
        active_model_badge(),
    )


def _admin_compose_e2e(
    e2e_vid: str,
    det_vid: str,
    rec_vid: str,
    eval_after: bool,
    eval_manifest_override: str,
    device: str,
    password: str,
) -> tuple[str, list[list[Any]], Any, Any, Any, Any, str, str]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败。", *_refresh_admin_view()
    if not det_vid or not rec_vid:
        return "⚠️ 请同时选择检测模型版本和识别模型版本。", *_refresh_admin_view()
    vid = (e2e_vid or f"e2e-{det_vid}-{rec_vid}").strip()
    try:
        entry = compose_e2e_version(vid, det_vid, rec_vid, registry_path=REGISTRY_PATH)
        eval_note = ""
        if eval_after:
            cfg = load_yaml(REPO_ROOT / "configs" / "project.yaml")
            ds_ids = _list_dataset_version_ids()
            if eval_manifest_override.strip():
                ep = Path(eval_manifest_override.strip())
            elif ds_ids:
                ep = REPO_ROOT / "data" / "versions" / ds_ids[-1] / "manifests" / "test.jsonl"
            elif (REPO_ROOT / "data" / "staging" / "test_60" / "test_60_manifest.jsonl").exists():
                ep = REPO_ROOT / "data" / "staging" / "test_60" / "test_60_manifest.jsonl"
            else:
                ep = REPO_ROOT / "data" / "staging" / "test_5" / "test_5_manifest.jsonl"
            out_dir = REPO_ROOT / "runs" / "eval_cache"
            m = run_evaluation(
                eval_manifest=ep,
                repo_root=REPO_ROOT,
                cfg=cfg,
                yolo_weights=entry["yolo_model_path"],
                rec_model_name=entry["ppocr_rec_model_name"],
                rec_model_dir=entry["ppocr_rec_model_dir"] or None,
                device=device,
                out_path=out_dir / f"{vid}_{ep.stem}.json",
                latency_warmup=3,
                latency_iters=15,
                run_decoupled_rec=True,
            )
            entry["metrics"] = m["overall"]
            entry["size_mb"] = m["overall"]["total_size_mb"]
            register_version(entry, registry_path=REGISTRY_PATH)
            ov = m["overall"]
            eval_note = f" ｜ 已评测：`mAP@0.5={ov.get('det_map50')}`、`识别准确率={ov.get('rec_gt_exact_acc')}`、`E2E F1={ov.get('e2e_f1')}`、`P50={ov.get('latency_ms_p50')} ms`"
        return f"✅ 已组装并注册端到端版本 `{vid}` = 检测 `{det_vid}` + 识别 `{rec_vid}`{eval_note}。", *_refresh_admin_view()
    except Exception as exc:
        return f"❌ 组装失败：{exc}", *_refresh_admin_view()


def _admin_switch(version_id: str, force_override: bool, password: str) -> tuple[str, list[list[Any]], Any, Any, Any, Any, str, str]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败，拒绝切换。", *_refresh_admin_view()
    try:
        target = switch_active_version(
            version_id,
            REGISTRY_PATH,
            ACTIVE_META_PATH,
            enforce_gate=True,
            force=bool(force_override),
        )
        reset_pipeline_cache()
        gate_note = "（已跳过准入门禁强制上线）" if force_override else "（已通过指标准入校验）"
        return (
            f"✅ 已切换线上端到端版本为 `{target['version_id']}`{gate_note}（检测 `{target.get('det_version_id') or '-'}` + 识别 `{target.get('rec_version_id') or '-'}`），"
            "用户端与 Label Studio ML Backend 将在下一次请求时自动热加载。",
            *_refresh_admin_view(),
        )
    except Exception as exc:
        return f"❌ 切换被拦截/失败：{exc}（若确认需灰测/实验切换，可勾选“强制上线”后重试）", *_refresh_admin_view()


def _admin_rollback(password: str) -> tuple[str, list[list[Any]], Any, Any, Any, Any, str, str]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败，拒绝回退。", *_refresh_admin_view()
    try:
        target = rollback_version(REGISTRY_PATH, ACTIVE_META_PATH)
        reset_pipeline_cache()
        return f"↩️ 已回退至上一端到端版本 `{target['version_id']}`。", *_refresh_admin_view()
    except Exception as exc:
        return f"⚠️ 回退失败：{exc}", *_refresh_admin_view()


def _list_dataset_version_ids() -> list[str]:
    import json

    reg_path = REPO_ROOT / "data" / "versions" / "registry.json"
    if not reg_path.exists():
        return []
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    return [str(v["version"]) for v in reg.get("versions", [])]


def _format_train_job_view() -> tuple[str, str, list[list[Any]], str | None]:
    st = get_job_status(REPO_ROOT, max_log_lines=40)
    status = st.get("status", "idle")
    if status == "idle":
        return "当前状态：空闲（暂无后台训练任务）。", "", [], None
    header = (
        f"- **任务 ID**：`{st.get('run_id', '-')}` ｜ **状态**：**`{status}`** ｜ "
        f"**阶段**：`{st.get('phase', '-')}` ｜ **数据集**：`{st.get('dataset_version', '-')}` ｜ **模式**：`{st.get('mode', '-')}`"
    )
    if status == "failed":
        header += f"\n- **错误信息**：`{st.get('error', '')}`"
    metrics = st.get("metrics") or {}
    delta = st.get("delta") or {}
    if metrics:
        def _fmt_d(key: str) -> str:
            val = delta.get(f"delta_{key}")
            return f"（Δ `{val:+.4f}`）" if isinstance(val, (int, float)) else ""

        same_tag = "同集可比" if st.get("same_testset") else "⚠ 非同集"
        header += (
            f"\n- **定量评估（vs `{st.get('baseline_version', '-')}` ｜ `{metrics.get('images', '-')}` 张 ｜ {same_tag}）**：\n"
            f"  - `mAP@0.5`: **`{metrics.get('det_map50', '-')}`** {_fmt_d('det_map50')} ｜ "
            f"`Det Hmean`: **`{metrics.get('det_hmean', '-')}`** {_fmt_d('det_hmean')}\n"
            f"  - `GT 识别准确率`: **`{metrics.get('rec_gt_exact_acc', '-')}`** {_fmt_d('rec_gt_exact_acc')} ｜ "
            f"`E2E F1`: **`{metrics.get('e2e_f1', '-')}`** {_fmt_d('e2e_f1')}\n"
            f"  - `P50/P95 时延`: **`{metrics.get('latency_ms_p50', '-')}` / `{metrics.get('latency_ms_p95', '-')}` ms** {_fmt_d('latency_ms_p50')} ｜ "
            f"`模型总体积`: **`{metrics.get('total_size_mb', '-')}` MB** {_fmt_d('total_size_mb')}"
        )
    curves_png: str | None = None
    cand_png = st.get("curves_png") or ""
    if cand_png and Path(cand_png).exists():
        curves_png = cand_png
    elif st.get("run_dir"):
        fallback_png = Path(st["run_dir"]) / "curves" / "training_curves.png"
        if fallback_png.exists():
            curves_png = fallback_png.as_posix()
    if curves_png:
        header += f"\n- **复盘曲线已存盘**：`{curves_png}`"

    slice_rows: list[list[Any]] = []
    for k, v in sorted((st.get("by_imaging_condition") or {}).items()):
        slice_rows.append([k, v.get("images", 0), v.get("gt_boxes", 0), v.get("det_hmean", 0), v.get("rec_exact_acc", 0), v.get("e2e_f1", 0)])
    return header, st.get("log_tail", ""), slice_rows, curves_png


def _admin_start_train(
    ds_version: str,
    mode: str,
    yolo_weights: str,
    yolo_epochs: int,
    yolo_batch: int,
    rec_epochs: int,
    rec_batch: int,
    rec_pretrained: str,
    device: str,
    eval_manifest_override: str,
    password: str,
) -> tuple[str, str, str, list[list[Any]], str | None]:
    if not _check_admin_auth(password):
        info, log_t, slices, cpng = _format_train_job_view()
        return "⛔ 管理员口令校验失败。", info, log_t, slices, cpng
    if not ds_version:
        info, log_t, slices, cpng = _format_train_job_view()
        return "⚠️ 尚无已发布数据集版本，请先发布 `v0`。", info, log_t, slices, cpng
    try:
        res = start_training_job(
            repo_root=REPO_ROOT,
            dataset_version=ds_version,
            mode=mode,
            yolo_base_weights=(yolo_weights or "yolo11n-obb.pt").strip(),
            yolo_epochs=int(yolo_epochs),
            yolo_batch=int(yolo_batch),
            rec_epochs=int(rec_epochs),
            rec_batch=int(rec_batch),
            rec_pretrained=(rec_pretrained or "").strip(),
            device=device,
            eval_manifest_override=(eval_manifest_override or "").strip() or None,
        )
        msg = f"🚀 已启动后台训练任务 `{res['run_id']}`（模式：`{mode}`，数据集：`{ds_version}`，设备：`{device}`），训练评测完成后自动绘制并存盘变化曲线。"
    except Exception as exc:
        msg = f"❌ 启动失败：{exc}"
    info, log_t, slices, cpng = _format_train_job_view()
    return msg, info, log_t, slices, cpng


def _admin_eval_active_baseline(ds_version: str, device: str, eval_manifest_override: str, password: str) -> tuple[str, list[list[Any]], list[list[Any]]]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败。", list_registry_rows(REGISTRY_PATH), []
    try:
        cfg = load_yaml(REPO_ROOT / "configs" / "project.yaml")
        if eval_manifest_override.strip():
            eval_path = Path(eval_manifest_override.strip())
        elif ds_version:
            eval_path = REPO_ROOT / "data" / "versions" / ds_version / "manifests" / "test.jsonl"
        elif (REPO_ROOT / "data" / "staging" / "test_60" / "test_60_manifest.jsonl").exists():
            eval_path = REPO_ROOT / "data" / "staging" / "test_60" / "test_60_manifest.jsonl"
        else:
            eval_path = REPO_ROOT / "data" / "staging" / "test_5" / "test_5_manifest.jsonl"
        reg = load_registry(REGISTRY_PATH)
        active_id = reg.get("active_version_id", "pretrained-v0")
        entry = get_version(active_id, REGISTRY_PATH)
        if not entry:
            return f"❌ 未找到激活模型：{active_id}", list_registry_rows(REGISTRY_PATH), []
        out_json = REPO_ROOT / "runs" / "eval_cache" / f"{active_id}_{eval_path.stem}.json"
        metrics = run_evaluation(
            eval_manifest=eval_path,
            repo_root=REPO_ROOT,
            cfg=cfg,
            yolo_weights=entry["yolo_model_path"],
            rec_model_name=entry.get("ppocr_rec_model_name", "PP-OCRv5_mobile_rec"),
            rec_model_dir=entry.get("ppocr_rec_model_dir") or None,
            device=device,
            out_path=out_json,
            latency_warmup=3,
            latency_iters=15,
            run_decoupled_rec=True,
        )
        entry["metrics"] = metrics["overall"]
        entry["eval_manifest"] = eval_path.resolve().as_posix()
        entry["size_mb"] = metrics["overall"].get("total_size_mb", entry.get("size_mb"))
        register_version(entry, registry_path=REGISTRY_PATH)
        slice_rows = [
            [k, v.get("images", 0), v.get("gt_boxes", 0), v.get("det_hmean", 0), v.get("rec_exact_acc", 0), v.get("e2e_f1", 0)]
            for k, v in sorted(metrics.get("by_imaging_condition", {}).items())
        ]
        ov = metrics["overall"]
        msg = (
            f"✅ 已完成激活模型 `{active_id}` 在 `{eval_path.name}` 上的基线评测并写回注册表："
            f"`mAP@0.5={ov.get('det_map50')}`、`GT识别准确率={ov.get('rec_gt_exact_acc')}`、"
            f"`E2E F1={ov.get('e2e_f1')}`、`P50={ov.get('latency_ms_p50')} ms`、`体积={ov.get('total_size_mb')} MB`。"
        )
        return msg, list_registry_rows(REGISTRY_PATH), slice_rows
    except Exception as exc:
        return f"❌ 评测失败：{exc}", list_registry_rows(REGISTRY_PATH), []


def _admin_export_variant(
    source_version_id: str,
    variant_type: str,
    new_version_id: str,
    prune_amount: float,
    eval_after_export: bool,
    eval_manifest_override: str,
    device: str,
    password: str,
) -> tuple[str, list[list[Any]], Any, Any, Any, Any, str, str]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败。", *_refresh_admin_view()
    src_entry = get_version(source_version_id, REGISTRY_PATH)
    if not src_entry:
        return f"❌ 未找到源版本：{source_version_id}", *_refresh_admin_view()
    src_path = Path(src_entry["yolo_model_path"])
    if not src_path.exists():
        return f"❌ 源权重不存在：`{src_path}`。", *_refresh_admin_view()

    vid = (new_version_id or f"{source_version_id}-{variant_type}").strip()
    out_dir = REPO_ROOT / "runs" / "optimized" / vid
    parent_metrics = src_entry.get("metrics", {})
    try:
        if variant_type == "onnx":
            meta = export_yolo_onnx(src_path, out_dir, vid, half=False, parent_metrics=parent_metrics, registry_path=REGISTRY_PATH)
        elif variant_type == "quantized_fp16":
            meta = export_yolo_onnx(src_path, out_dir, vid, half=True, parent_metrics=parent_metrics, registry_path=REGISTRY_PATH)
        elif variant_type == "quantized_int8":
            if src_path.suffix.lower() != ".onnx":
                raise ValueError("INT8 动态量化需要选择 `.onnx` 源版本。")
            meta = quantize_onnx_dynamic_int8(src_path, out_dir, vid, parent_metrics=parent_metrics, registry_path=REGISTRY_PATH)
        else:
            meta = prune_yolo_l1_unstructured(src_path, out_dir, vid, amount=float(prune_amount), parent_metrics=parent_metrics, registry_path=REGISTRY_PATH)

        eval_note = ""
        if eval_after_export:
            cfg = load_yaml(REPO_ROOT / "configs" / "project.yaml")
            ds_ids = _list_dataset_version_ids()
            if eval_manifest_override.strip():
                ep = Path(eval_manifest_override.strip())
            elif ds_ids:
                ep = REPO_ROOT / "data" / "versions" / ds_ids[-1] / "manifests" / "test.jsonl"
            elif (REPO_ROOT / "data" / "staging" / "test_60" / "test_60_manifest.jsonl").exists():
                ep = REPO_ROOT / "data" / "staging" / "test_60" / "test_60_manifest.jsonl"
            else:
                ep = REPO_ROOT / "data" / "staging" / "test_5" / "test_5_manifest.jsonl"
            eval_dev = "cpu" if variant_type == "quantized_int8" else device
            m = run_evaluation(
                eval_manifest=ep,
                repo_root=REPO_ROOT,
                cfg=cfg,
                yolo_weights=meta["yolo_model_path"],
                rec_model_name=src_entry.get("ppocr_rec_model_name", "PP-OCRv5_mobile_rec"),
                rec_model_dir=src_entry.get("ppocr_rec_model_dir") or None,
                device=eval_dev,
                out_path=out_dir / "metrics.json",
                latency_warmup=3,
                latency_iters=15,
                run_decoupled_rec=False,
            )
            meta["metrics"] = m["overall"]
            meta["size_mb"] = m["overall"].get("total_size_mb", meta.get("size_mb"))
            register_version(meta, registry_path=REGISTRY_PATH)
            delta = compute_metric_delta(m["overall"], parent_metrics)
            eval_note = f" ｜ 已测速评测：`mAP@0.5={m['overall'].get('det_map50')}`、`P50={m['overall'].get('latency_ms_p50')} ms`（Δ `{delta.get('delta_latency_ms_p50')}`）"

        return (
            f"✅ 已生成并注册 `{meta['version_id']}`（大小 `{meta.get('size_mb')} MB`，稀疏度 `{meta.get('sparsity_pct', 0)}%`）{eval_note}。",
            *_refresh_admin_view(),
        )
    except Exception as exc:
        return f"❌ 导出失败：{exc}", *_refresh_admin_view()


def _render_ls_live_status() -> str:
    url = os.getenv("LABEL_STUDIO_URL", "http://127.0.0.1:8083").rstrip("/")
    api_key = os.getenv("LABEL_STUDIO_API_KEY", "").strip()
    title = os.getenv("LABEL_STUDIO_PROJECT_TITLE", "SceneText-Flywheel-SchemeB")
    if not api_key:
        return (
            f"- **连接状态**：未配置 `LABEL_STUDIO_API_KEY`（地址：`{url}`）  \n"
            f"- 请在 Label Studio 登录后获取 Access Token 并填入 `.env`。"
        )
    try:
        from src.ls_bridge.client import LabelStudioClient

        # Avoid proxy hijacking localhost requests
        prev_no_proxy = os.environ.get("NO_PROXY", "")
        if "127.0.0.1" not in prev_no_proxy:
            os.environ["NO_PROXY"] = (prev_no_proxy + ",127.0.0.1,localhost").strip(",")
        client = LabelStudioClient(url, api_key, timeout=5)
        st = client.get_project_stats(title=title)
        if not st.get("has_project"):
            return f"- **连接状态**：已连接 `{url}`，但尚无项目。"
        return (
            f"- **连接状态**：已连接 [`{st['title']}` (project #{st['project_id']})]({st['url']})  \n"
            f"- **任务总数**：**`{st['total_tasks']}`** | **已标注**：**`{st['annotated_tasks']}`** | "
            f"**未标注**：**`{st['unlabeled_tasks']}`** | 跳过：`{st['skipped_tasks']}` | 预标注条目：`{st['total_predictions']}`"
        )
    except Exception as exc:
        return f"- **连接状态**：连接失败（`{url}`）：`{exc}`"


def _render_staging_status() -> str:
    STAGING_BUFFER.seed_initial_if_needed()
    st = STAGING_BUFFER.get_stats()
    tr_src = st["train_by_source"]
    te_src = st["test_by_source"]
    latest = f"`{st['latest_published_version']}`" if st["latest_published_version"] else "**尚未发布（待发布 `v0`）**"
    last_pull = st.get("last_pull_summary")
    pull_line = ""
    if last_pull:
        pull_line = (
            f"\n- **最近一次拉取**：读取 `{last_pull['pulled_total']}` 条，"
            f"新增训练集 `+{last_pull['added_train']}` / 测试集 `+{last_pull['added_test']}`，"
            f"去重跳过 `{last_pull['skipped_already_staged_or_published']}` 条（测试比例 `{last_pull['test_ratio']}`）"
        )
    return (
        f"- **已发布最新版本**：{latest} ｜ **建议下一版本**：`{st['suggested_next_version']}`  \n"
        f"- **暂存区当前待发布数量（合计 `{st['total_staged']}` 张）**：\n"
        f"  - **训练集 (`train`)**：**`{st['train_count']}`** 张（初始自采 `{tr_src['initial_self']}` / 公开数据 `{tr_src['public']}` / 线上回流 `{tr_src['online_reflow']}`）\n"
        f"  - **公开数据 (`public`)**：**`{st['public_count']}`** 张（发布前可手动合并，或发布时自动合并入训练集）\n"
        f"  - **测试集 (`test`)**：**`{st['test_count']}`** 张（初始自采 `{te_src['initial_self']}` / 公开数据 `{te_src['public']}` / 线上回流 `{te_src['online_reflow']}`）"
        f"{pull_line}"
    )


def _admin_pull_and_split(test_ratio: float, default_src_cat: str, password: str) -> tuple[str, str, str, list[list[Any]]]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败。", _render_ls_live_status(), _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions")
    url = os.getenv("LABEL_STUDIO_URL", "http://127.0.0.1:8083").rstrip("/")
    api_key = os.getenv("LABEL_STUDIO_API_KEY", "").strip()
    title = os.getenv("LABEL_STUDIO_PROJECT_TITLE", "SceneText-Flywheel-SchemeB")
    if not api_key:
        return "❌ 缺少 LABEL_STUDIO_API_KEY。", _render_ls_live_status(), _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions")
    try:
        prev_np = os.environ.get("NO_PROXY", "")
        if "127.0.0.1" not in prev_np:
            os.environ["NO_PROXY"] = (prev_np + ",127.0.0.1,localhost").strip(",")
        cfg = load_yaml(REPO_ROOT / "configs" / "project.yaml")
        summary = STAGING_BUFFER.pull_and_split_from_ls(
            ls_url=url,
            ls_api_key=api_key,
            project_title=title,
            test_ratio=float(test_ratio),
            seed=int(cfg["project"]["seed"]),
            default_source_category=default_src_cat,
            ignore_token=str(cfg["canonical_labels"]["ignore_token"]),
        )
        msg = (
            f"✅ 已从 Label Studio 拉取 `{summary['pulled_total']}` 条已完成标注："
            f"新增 **训练集 `+{summary['added_train']}`**、**测试集 `+{summary['added_test']}`**，"
            f"跳过已暂存/已发布 `{summary['skipped_already_staged_or_published']}` 条。"
        )
    except Exception as exc:
        msg = f"❌ 拉取失败：{exc}"
    return msg, _render_ls_live_status(), _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions")


def _admin_merge_public(password: str) -> tuple[str, str, list[list[Any]]]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败。", _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions")
    try:
        res = STAGING_BUFFER.merge_public_into_train()
        if res["merged"] == 0:
            msg = "ℹ️ 暂存区当前没有待合并的公开数据。"
        else:
            msg = f"✅ 已将 **`{res['merged']}`** 张公开数据合并入训练集（保留 `source_category=public` 来源标签）；当前训练集 `{res['train_count']}` 张、公开数据 `{res['public_count']}` 张。"
    except Exception as exc:
        msg = f"❌ 合并失败：{exc}"
    return msg, _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions")


def _admin_publish_and_clear(version_input: str, val_ratio: float, notes: str, password: str) -> tuple[str, str, str, list[list[Any]], Any]:
    if not _check_admin_auth(password):
        return "⛔ 管理员口令校验失败。", _render_ls_live_status(), _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions"), gr.update()
    try:
        cfg = load_yaml(REPO_ROOT / "configs" / "project.yaml")
        manifest = STAGING_BUFFER.publish_and_clear(
            cfg=cfg,
            version=version_input.strip() or None,
            val_ratio=float(val_ratio),
            seed=int(cfg["project"]["seed"]),
            notes=notes.strip(),
        )
        next_ver = STAGING_BUFFER.suggest_next_version()
        sc = manifest["source_composition"]["overall"]["categories"]
        msg = (
            f"🚀 已发布数据集版本 **`{manifest['version']}`**（`total={manifest['total_images']}`: "
            f"`train={manifest['splits']['train']['images']}`, `val={manifest['splits']['val']['images']}`, "
            f"`test={manifest['splits']['test']['images']}`, +{manifest['delta_test_count']} 测试增量；"
            f"初始自采 `{sc['initial_self']['count']}` / 公开数据 `{sc['public']['count']}` / 线上回流 `{sc['online_reflow']['count']}`），"
            "并已清空暂存区（`0 / 0 / 0`）准备下一轮累积。"
        )
        return msg, _render_ls_live_status(), _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions"), gr.update(value=next_ver)
    except Exception as exc:
        return f"❌ 发布失败：{exc}", _render_ls_live_status(), _render_staging_status(), list_version_rows(REPO_ROOT / "data" / "versions"), gr.update()


def build_admin_app() -> tuple[gr.Blocks, dict[str, Any]]:
    discover_local_models(REPO_ROOT / "runs", REGISTRY_PATH)
    reg = load_registry(REGISTRY_PATH)
    init_choices = [v["version_id"] for v in reg["versions"]]
    init_det_choices = [v["version_id"] for v in reg.get("det_versions", [])]
    init_rec_choices = [v["version_id"] for v in reg.get("rec_versions", [])]
    init_active = reg.get("active_version_id", init_choices[0] if init_choices else "")
    init_md, init_err_rows, init_recent_rows = _render_queue_stats()
    init_ds_ids = _list_dataset_version_ids()
    init_job_md, init_job_log, init_slice_rows, init_curves_png = _format_train_job_view()
    admin_hint = "已启用 `ADMIN_PASSWORD` 校验" if os.getenv("ADMIN_PASSWORD") else "本地免密模式（生产环境请设置 `ADMIN_PASSWORD`）"
    demo, launch_extras = make_blocks("OCR 闭环管理控制台（Admin）")

    with demo:
        gr.Markdown("# OCR 闭环管理控制台（独立管理端口）")
        banner_md = gr.Markdown(active_model_badge(), elem_classes=["status-pill"])
        gr.Markdown(f"> 权限状态：{admin_hint}")

        with gr.Row():
            admin_pw = gr.Textbox(label="管理员口令（设置 ADMIN_PASSWORD 时必填）", type="password", scale=2)
            refresh_reg_btn = gr.Button("刷新注册表（自动发现 runs/ 与本地缓存）", scale=1)

        admin_info_md = gr.Markdown(f"当前线上端到端版本：`{init_active}` | 可回退历史栈：`{reg.get('previous_version_stack', [])}`")
        reg_tbl = gr.Dataframe(
            headers=["端到端版本ID", "检测版本(Det)", "识别版本(Rec)", "类型", "总体积(MB)", "剪枝稀疏度", "mAP@0.5", "Det Hmean", "识别准确率", "E2E F1", "P50时延(ms)", "状态"],
            value=list_registry_rows(REGISTRY_PATH),
            interactive=False,
            label="端到端模型版本注册表（支持任意检测 × 识别独立组合 + 轻量化变体）",
        )

        with gr.Row():
            ver_dd = gr.Dropdown(choices=init_choices, value=init_active, label="选择线上端到端版本", scale=2)
            force_switch_cb = gr.Checkbox(value=False, label="强制上线（跳过指标准入校验）", scale=1)
            switch_btn = gr.Button("一键切换至所选端到端版本", variant="primary", scale=1)
            rollback_btn = gr.Button("一键回退至上一端到端版本", variant="secondary", scale=1)
        admin_action_msg = gr.Markdown()

        gr.Markdown("---\n### 端到端模型版本独立组装（任意检测版本 × 任意识别版本）")
        with gr.Row():
            comp_det_dd = gr.Dropdown(choices=init_det_choices, value=init_det_choices[-1] if init_det_choices else None, label="检测模型版本（YOLO-OBB / ONNX / 剪枝 / PP-OCR Det）")
            comp_rec_dd = gr.Dropdown(choices=init_rec_choices, value=init_rec_choices[-1] if init_rec_choices else None, label="识别模型版本（PP-OCRv5_mobile / server / 微调）")
            comp_vid_box = gr.Textbox(value="", placeholder="例如 e2e-v0-obb-recft", label="新端到端版本 ID")
        with gr.Row():
            comp_eval_cb = gr.Checkbox(value=True, label="组装后立即在锁定测试集评测（mAP@0.5 / 识别准确率 / 时延 / 体积）")
            compose_btn = gr.Button("组装并注册为端到端版本", variant="primary")
        compose_msg = gr.Markdown()

        gr.Markdown("---\n### 模型训练与锁定测试集定量评测（YOLO-OBB + PP-OCRv5_mobile_rec）")
        with gr.Row():
            train_ds_dd = gr.Dropdown(choices=init_ds_ids, value=init_ds_ids[-1] if init_ds_ids else None, label="选择训练数据集版本")
            train_mode_dd = gr.Dropdown(
                choices=[
                    ("联合微调（YOLO-OBB + PP-OCRv5_mobile_rec）", "joint"),
                    ("仅微调检测（YOLO-OBB）", "yolo_only"),
                    ("仅微调识别（PP-OCRv5_mobile_rec）", "rec_only"),
                ],
                value="joint",
                label="训练模式",
            )
            train_device_dd = gr.Dropdown(choices=["cuda:0", "cpu"], value="cuda:0", label="设备")
        with gr.Row():
            train_yolo_w = gr.Textbox(value="yolo11n-obb.pt", label="YOLO 初始/增量权重")
            train_yolo_ep = gr.Number(value=20, precision=0, label="YOLO Epochs")
            train_yolo_bs = gr.Number(value=8, precision=0, label="YOLO Batch")
            train_rec_ep = gr.Number(value=10, precision=0, label="Rec Epochs")
            train_rec_bs = gr.Number(value=16, precision=0, label="Rec Batch")
        with gr.Row():
            train_rec_pre = gr.Textbox(
                value=(REPO_ROOT / "runs" / "pretrain" / "PP-OCRv5_mobile_rec_pretrained").as_posix(),
                placeholder="可选：PP-OCRv5_mobile_rec .pdparams 预训练权重路径",
                label="Rec 预训练权重（不含 .pdparams 后缀）",
            )
            train_eval_override = gr.Textbox(value="", placeholder="留空默认使用所选版本 manifests/test.jsonl", label="锁定测试集路径（可选覆盖）")
        with gr.Row():
            train_start_btn = gr.Button("启动后台训练与定量评测", variant="primary")
            eval_base_btn = gr.Button("仅评测当前激活模型（基线）", variant="secondary")
            train_refresh_btn = gr.Button("刷新训练状态与日志")
        train_action_msg = gr.Markdown()
        train_status_md = gr.Markdown(init_job_md, elem_classes=["kpi-card"])
        train_curves_img = gr.Image(
            value=init_curves_png,
            label="本轮训练与评测指标变化曲线（已自动存盘至 runs/jobs/<run_id>/curves/training_curves.png）",
            type="filepath",
            height=460,
        )
        train_log_box = gr.Code(value=init_job_log, language="shell", label="训练日志（最新 40 行）")
        slice_tbl = gr.Dataframe(
            headers=["成像条件切片", "图像数", "GT框数", "Det Hmean", "Rec Acc", "E2E F1"],
            value=init_slice_rows,
            interactive=False,
            label="锁定测试集成像条件分切片指标",
        )

        gr.Markdown("---\n### 生成轻量化部署变体（ONNX / FP16 / INT8 / L1 剪枝）")
        with gr.Row():
            opt_src_dd = gr.Dropdown(choices=init_choices, value=init_active, label="源模型版本")
            opt_type_dd = gr.Dropdown(
                choices=[
                    ("ONNX 导出", "onnx"),
                    ("FP16 量化 (ONNX)", "quantized_fp16"),
                    ("INT8 动态量化 (ONNX)", "quantized_int8"),
                    ("L1 非结构化剪枝 (.pt)", "pruned"),
                ],
                value="onnx",
                label="优化类型",
            )
            opt_vid = gr.Textbox(label="新版本 ID（可选）", placeholder="留空自动命名")
            opt_prune = gr.Slider(minimum=0.05, maximum=0.60, step=0.05, value=0.20, label="剪枝比例（仅 pruned 生效）")
        opt_eval_cb = gr.Checkbox(value=True, label="导出后立即在锁定测试集上评测精度 / 时延 / 体积并写入注册表")
        opt_btn = gr.Button("生成并注册轻量化版本")
        opt_msg = gr.Markdown()

        gr.Markdown("---\n### 用户反馈与待处理标注队列监控")
        with gr.Row():
            with gr.Column(scale=1):
                queue_stats_md = gr.Markdown(init_md, elem_classes=["kpi-card"])
                err_stat_tbl = gr.Dataframe(
                    headers=["错误类型", "计数"],
                    value=init_err_rows,
                    interactive=False,
                    label="错误类型分布",
                )
            with gr.Column(scale=2):
                recent_tbl = gr.Dataframe(
                    headers=["反馈ID", "优先级", "上报次数", "时间(UTC)", "模型版本", "判定", "错误类型", "LS状态", "改正文本"],
                    value=init_recent_rows,
                    interactive=False,
                    label="最近回流记录（最新 10 条）",
                )
                with gr.Row():
                    sync_fb_btn = gr.Button("一键同步待处理反馈至 Label Studio", variant="primary")
                    refresh_queue_btn = gr.Button("刷新待处理统计")
                sync_fb_msg = gr.Markdown()

        gr.Markdown("---\n### Label Studio 实时标注进度（API 实时查询）")
        ls_live_md = gr.Markdown(_render_ls_live_status(), elem_classes=["kpi-card"])

        gr.Markdown("---\n### 暂存区管理（拉取划分训练/测试 → 合并公开数据 → 发布资产并清空）")
        staging_md = gr.Markdown(_render_staging_status(), elem_classes=["kpi-card"])
        with gr.Row():
            pull_test_ratio = gr.Slider(minimum=0.0, maximum=0.5, step=0.05, value=0.20, label="新标注划分测试集比例")
            pull_default_src = gr.Dropdown(
                choices=[("初始自采 (initial_self)", "initial_self"), ("线上回流 (online_reflow)", "online_reflow"), ("公开数据 (public)", "public")],
                value="initial_self",
                label="默认来源标签（当任务未指定时）",
            )
            pull_split_btn = gr.Button("从 Label Studio 拉取已标注并划分训练/测试集", variant="primary")
            merge_pub_btn = gr.Button("合并公开数据到训练集", variant="secondary")
        with gr.Row():
            pub_ver_box = gr.Textbox(value=STAGING_BUFFER.suggest_next_version(), label="发布版本号（如 v0 / v1）")
            pub_val_ratio = gr.Slider(minimum=0.0, maximum=0.35, step=0.05, value=0.15, label="训练池再切分验证集 (val) 比例")
            pub_notes_box = gr.Textbox(label="版本备注", placeholder="例如：人工确认冷启动 + 公开数据")
            pub_clear_btn = gr.Button("发布数据集版本资产并清空暂存区", variant="stop")
        staging_action_msg = gr.Markdown()

        gr.Markdown("---\n### 数据集版本资产快照（来源构成与增量测试集）")
        ds_tbl = gr.Dataframe(
            headers=["版本", "父版本", "总数", "Train", "Val", "Test (+增量)", "初始自采", "公开数据", "线上回流", "防泄漏校验"],
            value=list_version_rows(REPO_ROOT / "data" / "versions"),
            interactive=False,
            label="Label Studio 标注资产版本（data/versions/registry.json）",
        )
        refresh_ds_btn = gr.Button("刷新 Label Studio 进度 / 暂存区 / 版本表")

        refresh_reg_btn.click(
            _refresh_admin_view,
            outputs=[reg_tbl, ver_dd, opt_src_dd, comp_det_dd, comp_rec_dd, admin_info_md, banner_md],
        )
        switch_btn.click(
            _admin_switch,
            inputs=[ver_dd, force_switch_cb, admin_pw],
            outputs=[admin_action_msg, reg_tbl, ver_dd, opt_src_dd, comp_det_dd, comp_rec_dd, admin_info_md, banner_md],
        )
        rollback_btn.click(
            _admin_rollback,
            inputs=[admin_pw],
            outputs=[admin_action_msg, reg_tbl, ver_dd, opt_src_dd, comp_det_dd, comp_rec_dd, admin_info_md, banner_md],
        )
        compose_btn.click(
            _admin_compose_e2e,
            inputs=[comp_vid_box, comp_det_dd, comp_rec_dd, comp_eval_cb, train_eval_override, train_device_dd, admin_pw],
            outputs=[compose_msg, reg_tbl, ver_dd, opt_src_dd, comp_det_dd, comp_rec_dd, admin_info_md, banner_md],
        )
        opt_btn.click(
            _admin_export_variant,
            inputs=[opt_src_dd, opt_type_dd, opt_vid, opt_prune, opt_eval_cb, train_eval_override, train_device_dd, admin_pw],
            outputs=[opt_msg, reg_tbl, ver_dd, opt_src_dd, comp_det_dd, comp_rec_dd, admin_info_md, banner_md],
        )
        train_start_btn.click(
            _admin_start_train,
            inputs=[train_ds_dd, train_mode_dd, train_yolo_w, train_yolo_ep, train_yolo_bs, train_rec_ep, train_rec_bs, train_rec_pre, train_device_dd, train_eval_override, admin_pw],
            outputs=[train_action_msg, train_status_md, train_log_box, slice_tbl, train_curves_img],
        )
        eval_base_btn.click(
            _admin_eval_active_baseline,
            inputs=[train_ds_dd, train_device_dd, train_eval_override, admin_pw],
            outputs=[train_action_msg, reg_tbl, slice_tbl],
        )
        train_refresh_btn.click(
            lambda: (*_format_train_job_view(), *_refresh_admin_view()[:6]),
            outputs=[train_status_md, train_log_box, slice_tbl, train_curves_img, reg_tbl, ver_dd, opt_src_dd, comp_det_dd, comp_rec_dd, admin_info_md],
        )
        def _admin_sync_feedback(pw: str):
            if not _check_admin_auth(pw):
                return "⛔ 管理员口令校验失败。", *_render_queue_stats(), _render_ls_live_status()
            try:
                res = FEEDBACK_QUEUE.sync_pending_to_ls()
                msg = f"✅ 已同步 **`{res['synced']}`** 条待处理反馈至 Label Studio project #{res['project_id']}（失败 `{res['failed']}` 条）。"
                if res["errors"]:
                    msg += f"\n- 错误明细：`{'; '.join(res['errors'][:3])}`"
            except Exception as exc:
                msg = f"❌ 同步失败：{exc}"
            return msg, *_render_queue_stats(), _render_ls_live_status()

        sync_fb_btn.click(_admin_sync_feedback, inputs=[admin_pw], outputs=[sync_fb_msg, queue_stats_md, err_stat_tbl, recent_tbl, ls_live_md])
        refresh_queue_btn.click(_render_queue_stats, outputs=[queue_stats_md, err_stat_tbl, recent_tbl])
        pull_split_btn.click(
            _admin_pull_and_split,
            inputs=[pull_test_ratio, pull_default_src, admin_pw],
            outputs=[staging_action_msg, ls_live_md, staging_md, ds_tbl],
        )
        merge_pub_btn.click(
            _admin_merge_public,
            inputs=[admin_pw],
            outputs=[staging_action_msg, staging_md, ds_tbl],
        )

        def _pub_and_refresh_dd(ver: str, val_r: float, notes: str, pw: str):
            msg, ls_md, st_md, tbl, ver_upd = _admin_publish_and_clear(ver, val_r, notes, pw)
            ds_ids = _list_dataset_version_ids()
            return msg, ls_md, st_md, tbl, ver_upd, gr.update(choices=ds_ids, value=ds_ids[-1] if ds_ids else None)

        pub_clear_btn.click(
            _pub_and_refresh_dd,
            inputs=[pub_ver_box, pub_val_ratio, pub_notes_box, admin_pw],
            outputs=[staging_action_msg, ls_live_md, staging_md, ds_tbl, pub_ver_box, train_ds_dd],
        )
        refresh_ds_btn.click(
            lambda: (
                _render_ls_live_status(),
                _render_staging_status(),
                list_version_rows(REPO_ROOT / "data" / "versions"),
                gr.update(choices=_list_dataset_version_ids(), value=_list_dataset_version_ids()[-1] if _list_dataset_version_ids() else None),
            ),
            outputs=[ls_live_md, staging_md, ds_tbl, train_ds_dd],
        )

    return demo, launch_extras


if __name__ == "__main__":
    app, extras = build_admin_app()
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_ADMIN_PORT", "7862")),
        **extras,
    )
