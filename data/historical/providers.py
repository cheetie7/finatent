from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Protocol
import json

import pandas as pd
import requests


@dataclass(frozen=True)
class Request:
    dataset: str
    endpoint: str
    params: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        payload = json.dumps([self.endpoint, self.params], sort_keys=True).encode()
        return sha256(payload).hexdigest()[:24]


class Provider(Protocol):
    name: str
    version: str

    def fetch(self, request: Request) -> pd.DataFrame: ...


class TemporarySourceError(Exception):
    pass


class BaoStock:
    name = "baostock"

    def __init__(self):
        from importlib.metadata import version

        import baostock

        self.api = baostock
        self.version = version("baostock")
        self.connected = False

    def fetch(self, request: Request) -> pd.DataFrame:
        if not self.connected:
            self.check(self.api.login())
            self.connected = True
        result = getattr(self.api, request.endpoint)(**request.params)
        rows = []
        while result.error_code == "0" and result.next():
            rows.append(result.get_row_data())
        self.check(result)
        return pd.DataFrame(rows, columns=result.fields, dtype="string")

    def check(self, result):
        if result.error_code == "0":
            return
        message = f"BaoStock {result.error_code}: {result.error_msg}"
        if result.error_code.startswith("10002") or result.error_code == "10001001":
            self.connected = False
            raise TemporarySourceError(message)
        raise ValueError(message)

    def close(self):
        if self.connected:
            self.api.logout()


class AKShare:
    name = "akshare"

    def __init__(self):
        import akshare

        self.api = akshare
        self.version = akshare.__version__

    def fetch(self, request: Request) -> pd.DataFrame:
        return getattr(self.api, request.endpoint)(**request.params)


class EvidenceFiles:
    name = "evidence"
    version = "1"

    def fetch(self, request: Request) -> pd.DataFrame:
        path = Path(request.params["path"])
        content = path.read_bytes()
        if sha256(content).hexdigest() != request.params["sha256"]:
            raise ValueError(f"Input changed: {path}")
        from io import BytesIO

        if path.suffix.lower() in {".xls", ".xlsx"}:
            return pd.read_excel(BytesIO(content), dtype="string", keep_default_na=False)
        return pd.read_csv(BytesIO(content), dtype="string", keep_default_na=False)

    @staticmethod
    def request(dataset: str, path: Path) -> Request:
        return Request(dataset, "read_file", {
            "path": str(path.resolve()),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        })


class OpenConstituents:
    name = "index_constitution"
    version = "1"

    def fetch(self, request: Request) -> pd.DataFrame:
        from io import BytesIO

        response = requests.get(request.params["url"], timeout=20)
        response.raise_for_status()
        return pd.read_csv(BytesIO(response.content), dtype="string")
