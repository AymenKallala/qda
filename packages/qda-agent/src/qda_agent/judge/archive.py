"""Archive accepted hand-ins from the judge's frozen copies."""

from __future__ import annotations

import json
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from subprocess import DEVNULL, run

from .ledger import Entry

_log = logging.getLogger(__name__)


class HandinArchive:
    """Upload each accepted digest once per search, outside the scheduler and its lock."""

    def __init__(self, prefix: str, records: Path) -> None:
        self.prefix = prefix
        self.records = records
        self.records.mkdir()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qda-archive")
        self.uploads: dict[str, Future[None]] = {}

    def submit(self, entry: Entry) -> None:
        """Called under the judge lock. Re-submitting a failed archive retries the same destination."""
        prior = self.uploads.get(entry.digest)
        if prior is None or (prior.done() and prior.exception() is not None):
            self.uploads[entry.digest] = self.worker.submit(self._upload, entry.id, entry.digest, entry.dir)

    def close(self) -> None:
        """Finish outstanding transfers before normal search shutdown."""
        self.worker.shutdown(wait=True)

    def _upload(self, entry: str, digest: str, frozen: Path) -> None:
        uri = f"{self.prefix}/{digest}"
        status = self.records / f"{digest}.json"

        def record(state: str, error: str = "") -> None:
            data = dict(handin=entry, tree_sha256=digest, uri=uri, state=state, error=error)
            pending = status.with_suffix(".tmp")
            pending.write_text(json.dumps(data) + "\n")
            pending.replace(status)

        try:
            record("uploading")
            # The judge retains valid hand-ins. Read that copy directly so archiving needs no extra shards.
            run(
                [
                    "gcloud",
                    "storage",
                    "rsync",
                    "--recursive",
                    "--checksums-only",
                    str(frozen),
                    uri + "/checkpoint",
                ],
                stdin=DEVNULL,
                check=True,
            )
            # Readers use this marker only after every object in the frozen tree has landed.
            run(
                ["gcloud", "storage", "cp", "-", uri + "/COMPLETE.json"],
                input=json.dumps({"tree_sha256": digest}) + "\n",
                text=True,
                check=True,
            )
        except Exception as err:
            _log.exception("GCS archive of hand-in %s to %s failed", entry, uri)
            record("failed", str(err))
            raise
        record("complete")
