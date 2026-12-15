"""Resolve GAP checkpoint paths, including checkpoints hosted on the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path

HF_PREFIX = "hf://"
# Released GAP adapter (VC-1 ViT-B frozen, 128 px, pre-trained on RoboMimic Lift).
DEFAULT_HF_CHECKPOINT = "hf://lambdavi/gap-adapter-vc1/gap_adapter_vc1_lift_128.pt"


def resolve_checkpoint(path: str) -> str:
    """Return a local file path for `path`.

    `hf://<user>/<repo>/<file>` is downloaded from the Hugging Face Hub (and cached);
    anything else is returned unchanged.
    """
    path = str(path)
    if not path.startswith(HF_PREFIX):
        return path
    parts = path[len(HF_PREFIX):].split("/")
    if len(parts) < 3:
        raise ValueError(f"Expected hf://<user>/<repo>/<file>, got {path!r}")
    from huggingface_hub import hf_hub_download

    repo_id, filename = "/".join(parts[:2]), "/".join(parts[2:])
    local = hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"Resolved {path} -> {local}")
    return str(Path(local))
