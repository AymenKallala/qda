"""Resolve a GCS prefix containing a Hugging Face checkpoint into a local model directory."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from qda_quant.io import qda_cache


def prefix(value: str) -> str:
    """Normalize a literal GCS prefix suitable for passing to gcloud."""
    uri = value.rstrip("/")
    if not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]*(?:/[^/\\*?\[\]#\x00-\x1f\x7f]+)*", uri) or any(
        part in (".", "..") for part in uri.removeprefix("gs://").split("/")
    ):
        raise ValueError("expected a literal gs://bucket[/prefix]")
    return uri


def _gcloud(*args: str) -> str:
    try:
        return subprocess.run(
            ["gcloud", "storage", *args],
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        ).stdout
    except FileNotFoundError as e:
        raise ValueError("reading a GCS model requires gcloud on PATH") from e
    except subprocess.CalledProcessError as e:
        raise ValueError(
            f"gcloud storage {args[0]} failed for {args[-2] if args[0] == 'cp' else args[-1]}: {e.stderr.strip()}"
        ) from e


def stage_model(raw: Any) -> Any:
    """Replace a GCS model with its pinned local input for search validation and candidate 0."""
    if (
        not isinstance(raw, dict)
        or not isinstance(uri := raw.get("model"), str)
        or not uri.startswith("gs://")
    ):
        return raw
    snapshot = ModelSnapshot.inspect(uri)
    local = str(snapshot.directory)
    settings = dict(raw)
    judge = settings.get("judge")
    if isinstance(judge, BaseModel):
        judge = judge.model_dump(exclude_unset=True)
    if isinstance(judge, dict) and str(judge.get("anchor", "")).startswith("gs://"):
        if str(judge["anchor"]).rstrip("/") != snapshot.uri:
            raise ValueError("a gs:// judge.anchor must identify the same checkpoint as model")
        settings["judge"] = {**judge, "anchor": local}
    scheduler = settings.get("scheduler", "qsched")
    if isinstance(scheduler, BaseModel):
        scheduler = scheduler.model_dump(exclude_unset=True)
    if scheduler == "qsched":
        scheduler = {"name": "qsched"}
    if isinstance(scheduler, dict) and scheduler.get("name", "qsched") == "qsched":
        paths = scheduler.get("readable", [])
        if isinstance(paths, list):
            readable = [p for p in paths if str(p).rstrip("/") not in (snapshot.uri, local)]
            settings["scheduler"] = {**scheduler, "readable": [*readable, local]}
    try:
        settings["model"] = str(snapshot.stage())
    except OSError as e:
        raise ValueError(f"could not stage model {uri}: {e}") from e
    return settings


@dataclass(frozen=True)
class ModelSnapshot:
    """One GCS listing, with the cache path shared by consumers of those exact generations."""

    uri: str
    generations: dict[str, str]
    directory: Path
    total_bytes: int
    weight_bytes: int

    @classmethod
    def inspect(cls, source: str) -> ModelSnapshot:
        """List object generations without downloading weights or creating cache directories."""
        uri = prefix(source)
        bucket, _, folder = uri.removeprefix("gs://").partition("/")
        start = folder + "/" if folder else ""
        objects = {}
        total_bytes = weight_bytes = 0
        for row in json.loads(_gcloud("ls", "--json", "--recursive", uri + "/")):
            if row["type"] != "cloud_object":
                continue
            meta = row["metadata"]
            name = meta["name"]
            if meta["bucket"] != bucket or not name.startswith(start):
                raise ValueError(f"unexpected object outside model prefix {uri}: {name}")
            if name.endswith("/"):  # Cloud Storage folder marker
                continue
            relative = name[len(start) :]
            if any(part in ("", ".", "..") for part in relative.split("/")):
                raise ValueError(f"invalid object path in {uri}: {name}")
            prefix(f"{uri}/{relative}")  # reject wildcard and generation syntax in an object's literal name
            generation = str(meta["generation"])
            if not generation.isdecimal():
                raise ValueError(f"invalid GCS generation for {name}: {generation}")
            objects[relative] = generation
            size = int(meta["size"])
            total_bytes += size
            if "/" not in relative and relative.endswith(".safetensors"):
                weight_bytes += size
        if "config.json" not in objects:
            raise ValueError(f"{uri}: expected a Hugging Face model directory containing config.json")
        identity = json.dumps([uri, objects], sort_keys=True).encode()
        key = hashlib.sha256(identity).hexdigest()
        return cls(uri, objects, qda_cache("gcs-models", key, "model").resolve(), total_bytes, weight_bytes)

    def copies(self, target: Path) -> list[tuple[str, Path]]:
        """The exact generation and destination of each download, also used by prepare's plan."""
        return [(f"{self.uri}/{name}#{gen}", target / name) for name, gen in sorted(self.generations.items())]

    def stage(self) -> Path:
        """Publish the whole snapshot atomically. Concurrent users of these generations share one copy."""
        from qda_kl.eval.suites import locked

        entry = self.directory.parent
        partial = entry.with_suffix(".partial")
        with locked(entry.with_suffix(".lock")):
            if self.directory.is_dir():
                return self.directory
            if partial.exists():  # a previous worker was killed before publishing
                shutil.rmtree(partial)
            if shutil.disk_usage(entry.parent).free < self.total_bytes:
                raise ValueError(
                    f"{self.uri} needs {self.total_bytes} bytes; set QDA_CACHE to a disk with room"
                )
            partial.mkdir(mode=0o700)
            try:
                model = partial / "model"
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(_download, self.copies(model)))
                for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                    if index in self.generations:
                        weights = json.loads((model / index).read_text()).get("weight_map")
                        if not isinstance(weights, dict) or not weights:
                            raise ValueError(f"{self.uri}/{index}: missing weight_map")
                        for name in weights.values():
                            if not isinstance(name, str) or name not in self.generations:
                                raise ValueError(f"{self.uri}/{index}: missing shard {name!r}")
                (partial / "source.json").write_text(
                    json.dumps({"uri": self.uri, "generations": self.generations}, sort_keys=True) + "\n"
                )
                partial.rename(entry)
            finally:
                if partial.exists():
                    shutil.rmtree(partial)
        return self.directory


def _download(copy: tuple[str, Path]) -> None:
    source, dest = copy
    dest.parent.mkdir(parents=True, exist_ok=True)
    _gcloud("cp", source, str(dest))
