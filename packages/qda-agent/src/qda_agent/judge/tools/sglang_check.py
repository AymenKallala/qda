"""SGLang counterpart of the judge's vLLM serving check on a frozen checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qda_kl.lifetime import owned
from qda_kl.sglang_local import serving
from serve_check import PROMPTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()
    reason = ""
    try:
        with owned(), serving(args.checkpoint, args.tp) as endpoint:
            identity = endpoint.identity(str(args.checkpoint))
            for prompt in PROMPTS:
                response = endpoint.request(
                    "/generate", {"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": 64}}
                )
                finish = response.get("meta_info", {}).get("finish_reason") or {}
                if not response.get("text", "").strip() or finish.get("type") not in ("stop", "length"):
                    reason = f"No complete answer for {prompt!r}"
                    break
            if endpoint.identity(str(args.checkpoint)) != identity:
                reason = "SGLang changed weights during the serving check"
    except Exception as error:
        reason = f"SGLang could not serve the checkpoint: {error}"
    args.out.write_text(json.dumps({"ok": not reason, "reason": reason}))


if __name__ == "__main__":
    main()
