"""Manage an SGLang server on the scheduled GPUs for one frozen checkpoint."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar
from urllib.error import HTTPError, URLError
from uuid import uuid4

from pydantic import Field
from qda_quant.step import Refused

from qda_kl.scorers import KLScorer, Outcome
from qda_kl.sglang import SGLangScorer


@contextmanager
def serving(checkpoint: Path, tp: int) -> Iterator[SGLangScorer]:
    """Run a foreground SGLang server and wait for this job's unique model name."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    alias = f"qda-{uuid4().hex}"
    command = json.loads(os.environ.get("QDA_JUDGE_SGLANG_COMMAND", "null"))
    command = command or [sys.executable, "-m", "sglang.launch_server"]
    server = subprocess.Popen(
        [
            *command,
            "--model-path",
            str(checkpoint),
            "--served-model-name",
            alias,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tp-size",
            str(tp),
        ],
        stdin=subprocess.DEVNULL,
    )
    scorer = SGLangScorer(url=f"http://127.0.0.1:{port}", served_model_name=alias)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise Refused(f"SGLang exited during startup with status {server.returncode}")
            try:
                scorer.identity(str(checkpoint))
                break
            except HTTPError as error:
                if error.code not in (502, 503, 504):
                    raise
            except (URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(1)
        else:
            raise Refused("SGLang did not become ready within 900 seconds")
        yield scorer
    finally:
        server.terminate()
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


class LocalSGLangScorer(KLScorer):
    """Score the checkpoint served by a fresh SGLang process on the assigned cards."""

    name: ClassVar[str] = "sglang_local"
    tp: int = Field(default=1, ge=1)

    def run(self, checkpoint: str, reference: Path, *, subset: str | None = None) -> Outcome:
        with serving(Path(checkpoint), self.tp) as scorer:
            return scorer.run(checkpoint, reference, subset=subset)
