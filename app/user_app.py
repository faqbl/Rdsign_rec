"""User-facing Gradio OCR portal: recognition visualization + feedback submission ONLY."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr
from PIL import Image

from app.ui_shared import (
    FEEDBACK_QUEUE,
    REGISTRY_PATH,
    draw_regions,
    get_live_pipeline,
    make_blocks,
)
from src.common import TextRegion
from src.feedback.queue import ERROR_TYPE_OPTIONS
from src.registry.model_registry import load_registry


def _run_inference(image_path: str | None) -> tuple[Any, list[list[Any]], str, str, dict[str, Any]]:
    if not image_path:
        return None, [], "请先上传待识别图像。", "{}", {}

    pipe, cfg, err = get_live_pipeline()
    if pipe is None:
        return Image.open(image_path), [], err, json.dumps({"error": err, "active_config": cfg}, ensure_ascii=False, indent=2), {
            "image_path": image_path,
            "model_version": cfg.get("model_version", "unknown"),
            "regions": [],
        }

    t0 = time.perf_counter()
    pred = pipe.predict_image(image_path)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    annotated = draw_regions(image_path, pred.regions)
    table_rows = [
        [
            f"#{idx}",
            reg.label,
            reg.text,
            f"{(reg.det_score or 0.0):.3f}",
            f"{(reg.rec_score or 0.0):.3f}",
        ]
        for idx, reg in enumerate(pred.regions, start=1)
    ]
    state = {
        "image_path": image_path,
        "model_version": cfg.get("model_version", "pretrained-v0"),
        "latency_ms": round(latency_ms, 1),
        "regions": [r.to_dict() for r in pred.regions],
    }
    msg = f"识别完成：检出 **{len(pred.regions)}** 处文本 | 耗时 **{latency_ms:.1f} ms**"
    return annotated, table_rows, msg, json.dumps(state, ensure_ascii=False, indent=2), state


def _submit_feedback(
    pred_state: dict[str, Any] | None,
    uploaded_image: str | None,
    verdict_choice: str,
    error_types: list[str],
    corrected_text: str,
    note: str,
) -> str:
    img_path = (pred_state or {}).get("image_path") or uploaded_image
    if not img_path or not Path(img_path).exists():
        return "⚠️ 请先上传或识别一张图片后再提交反馈。"

    raw_regs = (pred_state or {}).get("regions", [])
    regions = [TextRegion.from_dict(r) for r in raw_regs]
    model_version = str((pred_state or {}).get("model_version") or load_registry(REGISTRY_PATH).get("active_version_id", "pretrained-v0"))
    effective_verdict = "incorrect" if verdict_choice == "有误" else "correct"

    entry = FEEDBACK_QUEUE.enqueue(
        image_path=img_path,
        model_version=model_version,
        verdict=effective_verdict,
        error_types=list(error_types or []),
        corrected_text=corrected_text or "",
        note=note or "",
        regions=regions,
        push_to_ls=True,
    )

    if effective_verdict == "correct":
        return f"✅ 感谢反馈！记录编号：`{entry['feedback_id']}`。"
    if entry.get("deduplicated"):
        return (
            f"🔁 检测到重复异常图像（SHA-256 去重），已合并至 `{entry['feedback_id']}`"
            f"（累计上报 **{entry.get('report_count', 2)}** 次，优先级 **`{entry.get('priority', 'P0')}`**）。"
        )
    if entry["ls_status"] == "synced_to_ls":
        return (
            f"🚀 异常图像已回流至标注队列并同步 Label Studio（编号：`{entry['feedback_id']}`，"
            f"优先级：`{entry.get('priority', 'P1')}`，task_id=`{entry['ls_task_id']}`）。"
        )
    if entry["ls_status"] == "sync_failed":
        return (
            f"📥 异常图像已回流至本地标注队列（编号：`{entry['feedback_id']}`，"
            f"优先级：`{entry.get('priority', 'P1')}`；Label Studio 在线同步失败，已生成本地任务文件）。"
        )
    return f"📥 异常图像已回流至标注队列（编号：`{entry['feedback_id']}`，优先级：`{entry.get('priority', 'P1')}`）。"


def build_user_app() -> tuple[gr.Blocks, dict[str, Any]]:
    demo, launch_extras = make_blocks("自然场景文字识别服务")

    with demo:
        gr.Markdown("# 自然场景文字识别服务")
        pred_state = gr.State({})

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(label="上传待识别图像", type="filepath", height=340)
                run_btn = gr.Button("开始识别", variant="primary")
                infer_msg = gr.Markdown()
            with gr.Column(scale=1):
                out_img = gr.Image(label="检测框与识别结果", type="pil", height=340)
                result_tbl = gr.Dataframe(
                    headers=["ID", "类别", "识别文本", "检测置信度", "识别置信度"],
                    datatype=["str", "str", "str", "str", "str"],
                    interactive=False,
                    label="识别结果明细",
                )
                with gr.Accordion("查看原始 JSON", open=False):
                    raw_json = gr.Code(language="json")

        gr.Markdown("---\n### 结果反馈")
        with gr.Row():
            verdict_radio = gr.Radio(choices=["正确", "有误"], value="正确", label="识别结果是否正确？")
            err_checks = gr.CheckboxGroup(choices=ERROR_TYPE_OPTIONS, label="错误类型（有误时可选）")
        with gr.Row():
            corr_text = gr.Textbox(label="可选：改正文本（如 `#1: 正确文字; #2: ...`）", placeholder="留空也可以直接提交")
            user_note = gr.Textbox(label="备注 / 成像条件说明（如反光、模糊、遮挡）")
        fb_btn = gr.Button("提交反馈", variant="stop")
        fb_status = gr.Markdown()

        run_btn.click(_run_inference, inputs=[input_img], outputs=[out_img, result_tbl, infer_msg, raw_json, pred_state])
        fb_btn.click(
            _submit_feedback,
            inputs=[pred_state, input_img, verdict_radio, err_checks, corr_text, user_note],
            outputs=[fb_status],
        )

    return demo, launch_extras


if __name__ == "__main__":
    app, extras = build_user_app()
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_USER_PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
        **extras,
    )
