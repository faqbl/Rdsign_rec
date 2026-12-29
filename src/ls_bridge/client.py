"""REST API bridge for pushing pre-annotated tasks to Label Studio and pulling reviews."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import requests

from src.common import ImageRecord, load_yaml, read_jsonl, write_jsonl
from src.ls_bridge.converters import ls_results_to_regions


class LabelStudioClient:
    """Minimal dependency-free REST client for Label Studio."""

    def __init__(self, base_url: str, api_key: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Token {api_key}",
                "Content-Type": "application/json",
            }
        )

    def ensure_project(self, title: str, label_config_xml: str) -> int:
        resp = self.session.get(f"{self.base_url}/api/projects", timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", payload) if isinstance(payload, dict) else payload
        for proj in results:
            if proj.get("title") == title:
                return int(proj["id"])

        created = self.session.post(
            f"{self.base_url}/api/projects",
            json={"title": title, "label_config": label_config_xml},
            timeout=self.timeout,
        )
        created.raise_for_status()
        return int(created.json()["id"])

    def ensure_local_storage(self, project_id: int, path: str = "/label-studio/files/raw", title: str = "LocalRawImages") -> int:
        # Label Studio 1.x uses /api/storages/localfiles
        endpoint = f"{self.base_url}/api/storages/localfiles"
        resp = self.session.get(
            endpoint,
            params={"project": project_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        for storage in resp.json():
            if storage.get("path") == path:
                return int(storage["id"])
        created = self.session.post(
            endpoint,
            json={
                "project": project_id,
                "path": path,
                "title": title,
                "use_blob_urls": True,
                "regex_filter": r".*\.(jpg|jpeg|png|bmp|webp)$",
            },
            timeout=self.timeout,
        )
        created.raise_for_status()
        return int(created.json()["id"])

    def ensure_ml_backend(self, project_id: int, url: str, title: str = "YOLO-OBB + PP-OCRv5") -> int:
        resp = self.session.get(
            f"{self.base_url}/api/ml",
            params={"project": project_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        for ml in resp.json():
            if ml.get("url", "").rstrip("/") == url.rstrip("/"):
                return int(ml["id"])
        created = self.session.post(
            f"{self.base_url}/api/ml",
            json={
                "project": project_id,
                "url": url,
                "title": title,
                "is_interactive": False,
            },
            timeout=self.timeout,
        )
        created.raise_for_status()
        return int(created.json()["id"])

    def import_tasks(self, project_id: int, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        resp = self.session.post(
            f"{self.base_url}/api/projects/{project_id}/import",
            json=tasks,
            timeout=max(self.timeout, 120),
        )
        resp.raise_for_status()
        return resp.json()

    def export_annotations(self, project_id: int) -> list[dict[str, Any]]:
        resp = self.session.get(
            f"{self.base_url}/api/projects/{project_id}/export",
            params={"exportType": "JSON"},
            timeout=max(self.timeout, 120),
        )
        resp.raise_for_status()
        return resp.json()

    def get_project_stats(self, title: str | None = None) -> dict[str, Any]:
        """Fetch live task/annotated/unlabeled counts from Label Studio REST API."""
        resp = self.session.get(f"{self.base_url}/api/projects", timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        projects = payload.get("results", payload) if isinstance(payload, dict) else payload
        if not projects:
            return {"connected": True, "has_project": False, "projects": []}

        chosen = None
        if title:
            chosen = next((p for p in projects if p.get("title") == title), None)
        if chosen is None:
            chosen = projects[0]

        pid = int(chosen["id"])
        detail = self.session.get(f"{self.base_url}/api/projects/{pid}", timeout=self.timeout)
        detail.raise_for_status()
        info = detail.json()

        total = int(info.get("task_number") or 0)
        annotated = int(info.get("num_tasks_with_annotations") or 0)
        skipped = int(info.get("skipped_annotations_number") or 0)
        predictions = int(info.get("total_predictions_number") or 0)
        return {
            "connected": True,
            "has_project": True,
            "project_id": pid,
            "title": str(info.get("title", "")),
            "total_tasks": total,
            "annotated_tasks": annotated,
            "unlabeled_tasks": max(0, total - annotated),
            "skipped_tasks": skipped,
            "total_predictions": predictions,
            "url": f"{self.base_url}/projects/{pid}/data",
        }


def pull_reviewed_to_jsonl(
    exported_tasks: list[dict[str, Any]],
    source_records_by_id: dict[str, ImageRecord],
    ignore_token: str = "###",
) -> list[ImageRecord]:
    """Convert Label Studio exported JSON tasks back into canonical ImageRecords."""
    accepted: list[ImageRecord] = []
    for task in exported_tasks:
        anns = task.get("annotations", [])
        if not anns:
            continue
        data = task.get("data", {})
        image_id = str(data.get("image_id", ""))
        base = source_records_by_id.get(image_id)
        if base is None:
            continue
        # Take the most recently updated non-cancelled annotation
        valid_anns = [a for a in anns if not a.get("was_cancelled", False)]
        if not valid_anns:
            continue
        latest = sorted(valid_anns, key=lambda a: str(a.get("updated_at", "")))[-1]
        regions = ls_results_to_regions(
            results=latest.get("result", []),
            image_width=base.width,
            image_height=base.height,
            source="human",
            ignore_token=ignore_token,
        )
        accepted.append(
            ImageRecord(
                image_id=base.image_id,
                image_path=base.image_path,
                width=base.width,
                height=base.height,
                sha256=base.sha256,
                domain=base.domain,
                original_split=base.original_split,
                regions=regions,
                meta={**base.meta, "ls_task_id": task.get("id"), "annotation_source": "human"},
            )
        )
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser(description="Push/pull Label Studio tasks for a flywheel round")
    parser.add_argument("--config", default="configs/project.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup", help="Create/ensure project, local storage, and ML backend link")
    p_setup.add_argument("--url", default=None)
    p_setup.add_argument("--api-key", default=None)

    p_push = sub.add_parser("push", help="Import pre-annotated task JSON into Label Studio")
    p_push.add_argument("--tasks-json", required=True)
    p_push.add_argument("--url", default=None)
    p_push.add_argument("--api-key", default=None)

    p_pull = sub.add_parser("pull", help="Export completed human annotations back to canonical JSONL")
    p_pull.add_argument("--source-manifest", required=True)
    p_pull.add_argument("--out", required=True)
    p_pull.add_argument("--url", default=None)
    p_pull.add_argument("--api-key", default=None)

    p_pub = sub.add_parser("publish-version", help="Pull completed LS annotations and publish an immutable dataset version snapshot")
    p_pub.add_argument("--version", required=True)
    p_pub.add_argument("--parent-version", default=None)
    p_pub.add_argument("--source-category", default="online_reflow", choices=["initial_self", "public", "online_reflow"])
    p_pub.add_argument("--test-ratio-new", type=float, default=0.15)
    p_pub.add_argument("--val-ratio", type=float, default=0.15)
    p_pub.add_argument("--skip-crops", action="store_true")
    p_pub.add_argument("--notes", default="")
    p_pub.add_argument("--url", default=None)
    p_pub.add_argument("--api-key", default=None)

    args = parser.parse_args()
    cfg = load_yaml(args.config)
    ls_cfg = cfg["label_studio"]
    url = args.url or os.getenv("LABEL_STUDIO_URL") or ls_cfg["url"]
    api_key = args.api_key or os.getenv("LABEL_STUDIO_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing LABEL_STUDIO_API_KEY. Set env var or pass --api-key.")

    client = LabelStudioClient(url, api_key)
    xml_path = Path(cfg["project"]["repo_root"]) / ls_cfg["labeling_config_path"]
    project_id = client.ensure_project(ls_cfg["project_title"], xml_path.read_text(encoding="utf-8"))

    if args.cmd == "setup":
        sid = client.ensure_local_storage(project_id)
        mid = client.ensure_ml_backend(project_id, ls_cfg["ml_backend_url"])
        print(f"Label Studio ready: project_id={project_id} storage_id={sid} ml_backend_id={mid}")
    elif args.cmd == "push":
        import json

        tasks = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
        res = client.import_tasks(project_id, tasks)
        print(f"Imported {len(tasks)} tasks to project_id={project_id}: {res}")
    elif args.cmd == "pull":
        source_map = {r.image_id: r for r in read_jsonl(args.source_manifest)}
        exported = client.export_annotations(project_id)
        accepted = pull_reviewed_to_jsonl(exported, source_map, cfg["canonical_labels"]["ignore_token"])
        cnt = write_jsonl(accepted, args.out)
        print(f"Pulled {cnt} reviewed records from project_id={project_id} -> {args.out}")
    elif args.cmd == "publish-version":
        import tempfile
        import json

        from src.exporters.version_snapshot import load_ls_export_as_records, publish_dataset_version

        repo_root = Path(cfg["project"]["repo_root"]).resolve()
        exported = client.export_annotations(project_id)
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tmp:
            json.dump(exported, tmp, ensure_ascii=False)
            tmp_path = Path(tmp.name)
        try:
            recs = load_ls_export_as_records(
                tmp_path,
                repo_root=repo_root,
                default_source_category=args.source_category,
                ignore_token=cfg["canonical_labels"]["ignore_token"],
            )
        finally:
            tmp_path.unlink(missing_ok=True)
        manifest = publish_dataset_version(
            version=args.version,
            new_records=recs,
            repo_root=repo_root,
            cfg=cfg,
            parent_version=args.parent_version,
            test_ratio_new=args.test_ratio_new,
            val_ratio=args.val_ratio,
            seed=int(cfg["project"]["seed"]),
            default_source_category=args.source_category,
            skip_crops=args.skip_crops,
            notes=args.notes,
        )
        print(
            f"Published {manifest['version']} from Label Studio project_id={project_id}: "
            f"total={manifest['total_images']} train={manifest['splits']['train']['images']} "
            f"val={manifest['splits']['val']['images']} test={manifest['splits']['test']['images']} "
            f"(+{manifest['delta_test_count']} test delta)"
        )


if __name__ == "__main__":
    main()
