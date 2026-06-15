"""Block-length compatibility wrapper for public Dream DAPD."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lm_eval.api.registry import register_model

from .dream_dapd import DreamDAPDModel


@register_model("dream-dapd-block")
class DreamDAPDModelBlock(DreamDAPDModel):
    """Same paper DAPD implementation, with an explicit block_length default."""

    def __init__(self, block_length: int = 64, attention_scope: str = "global", **kwargs):
        if attention_scope != "global":
            raise ValueError("Public DAPD keeps attention_scope fixed to 'global'.")
        super().__init__(block_length=block_length, **kwargs)


if __name__ == "__main__":
    print("Dream DAPD block wrapper")
