"""Minimal per-request tracing: one trace per question with timed spans, tokens and cost.

Traces are appended as JSON lines to traces/<date>.jsonl. The format is close to OpenTelemetry
spans (name, start, duration, attributes) so it can be exported to Langfuse or an OTel backend later.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ragbench.config import ROOT

TRACE_DIR = ROOT / "traces"
_write_lock = threading.Lock()


class Trace:
    def __init__(self, name: str, user: str, attributes: dict | None = None):
        self.id = uuid.uuid4().hex
        self.name = name
        self.user = user
        self.started = datetime.now(timezone.utc).isoformat()
        self._t0 = time.perf_counter()
        self.attributes = dict(attributes or {})
        self.spans: list[dict] = []

    @contextmanager
    def span(self, name: str, **attributes):
        start = time.perf_counter()
        record = {"name": name, "start_ms": round(1000 * (start - self._t0), 1), "attributes": attributes}
        try:
            yield record["attributes"]
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            record["duration_ms"] = round(1000 * (time.perf_counter() - start), 1)
            self.spans.append(record)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.id,
            "name": self.name,
            "user": self.user,
            "started": self.started,
            "duration_ms": round(1000 * (time.perf_counter() - self._t0), 1),
            "attributes": self.attributes,
            "spans": self.spans,
        }

    def save(self, directory: Path | None = None) -> dict:
        directory = directory or TRACE_DIR
        d = self.to_dict()
        directory.mkdir(parents=True, exist_ok=True)
        with _write_lock, (directory / f"{datetime.now():%Y%m%d}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return d


def find_trace(trace_id: str, directory: Path | None = None) -> dict | None:
    directory = directory or TRACE_DIR
    if not directory.exists():
        return None
    for path in sorted(directory.glob("*.jsonl"), reverse=True):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if trace_id in line:
                    d = json.loads(line)
                    if d.get("trace_id") == trace_id:
                        return d
    return None
