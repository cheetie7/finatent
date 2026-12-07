from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from data.historical.providers import Provider, Request, TemporarySourceError


def write_parquet(frame: pd.DataFrame, path: Path, metadata: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if metadata:
        table = table.replace_schema_metadata({
            **(table.schema.metadata or {}),
            b"source": json.dumps(metadata, ensure_ascii=False).encode(),
        })
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        pq.write_table(table, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Cache:
    def __init__(self, root: Path):
        self.root = root
        self.tasks = []

    def load(self, provider: Provider, request: Request) -> pd.DataFrame:
        path = self.root / provider.name / provider.version / request.dataset / f"{request.key}.parquet"
        cached = path.exists()
        task = {"provider": provider.name, "endpoint": request.endpoint,
                "dataset": request.dataset, "params": request.params, "path": str(path)}
        try:
            if cached:
                frame = pq.read_table(path).to_pandas()
            else:
                frame = self.fetch(provider, request)
                write_parquet(frame, path, {
                    **task, "provider_version": provider.version,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                })
        except (ValueError, KeyError, IndexError, TypeError, RuntimeError, OSError,
                TemporarySourceError) as exc:
            self.tasks.append({**task, "status": "failed", "error": str(exc)})
            raise
        self.tasks.append({**task, "status": "ok" if len(frame) else "empty",
                           "cache_hit": cached, "rows": len(frame)})
        return frame

    @staticmethod
    def fetch(provider: Provider, request: Request) -> pd.DataFrame:
        for attempt in range(3):
            try:
                return provider.fetch(request)
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError,
                    TemporarySourceError, TimeoutError) as exc:
                if isinstance(exc, requests.HTTPError):
                    status = exc.response.status_code
                    if status != 429 and status < 500:
                        raise
                if attempt == 2:
                    raise
                sleep(2 ** attempt)
