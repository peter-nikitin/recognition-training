"""Publish a saved run to already imported Label Studio frames."""

import json
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from recognizer.label_studio_format import prediction


class LabelStudio:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.token = token

    def request(self, method, path, payload=None):
        request = Request(
            self.url + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Authorization": self.token, "Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Label Studio {method} {path} returned HTTP {error.code}: "
                               f"{error.read(800).decode(errors='replace')}") from error


def project_tasks(request, project_id):
    page = 1
    seen = 0
    while True:
        query = urlencode({"project": project_id, "page": page, "page_size": 100})
        response = request("GET", f"/api/tasks/?{query}")
        tasks = response["tasks"]
        yield from tasks
        seen += len(tasks)
        if seen >= response["total"]:
            return
        if not tasks:
            raise ValueError("Label Studio task listing ended before the reported total")
        page += 1


def publish(request, project_id, run):
    model_version = f"{run['algorithm']} · {run['run_id']}"
    frame_ids = set(run["frames"])
    tasks = {}
    for task in project_tasks(request, project_id):
        frame_id = task["data"].get("frame_id")
        if frame_id in frame_ids:
            if frame_id in tasks:
                raise ValueError(f"Multiple Label Studio tasks for frame {frame_id}")
            tasks[frame_id] = task["id"]
    if frame_ids != set(tasks):
        raise ValueError(f"Project is missing {len(frame_ids - set(tasks))} frames from the run")

    pending = []
    existing_count = 0
    for frame_id, frame in run["frames"].items():
        task_id = tasks[frame_id]
        expected = prediction(
            frame["width"], frame["height"],
            [SimpleNamespace(**reading) for reading in frame["readings"]],
            model_version=model_version,
        )
        task = request("GET", f"/api/tasks/{task_id}")
        if task["project"] != project_id or task["data"].get("frame_id") != frame_id:
            raise ValueError(f"Unexpected project or frame on Label Studio task {task_id}")
        saved = [p for p in task["predictions"] if p["model_version"] == model_version]
        if saved:
            if len(saved) != 1 or saved[0]["result"] != expected["result"]:
                raise ValueError(f"Conflicting predictions for {model_version} on task {task_id}")
            existing_count += 1
        else:
            pending.append({"task": task_id, "project": project_id, **expected})

    for item in pending:
        saved = request("POST", "/api/predictions/", item)
        if saved["model_version"] != model_version or saved["result"] != item["result"]:
            raise RuntimeError(f"Unexpected saved prediction on task {item['task']}")
    return {
        "run_id": run["run_id"],
        "project": project_id,
        "model_version": model_version,
        "created": len(pending),
        "already_present": existing_count,
    }
