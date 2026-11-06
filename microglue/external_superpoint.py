"""Load the externally installed LightGlue SuperPoint with local weights."""

import hashlib
import importlib
import importlib.util
import os
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import torch

_LIGHTGLUE_REVISION = "eb42fee2d71449efb0aa5c10549752b5d75384d8"
_EXPECTED_HASHES = {
    "superpoint.py": "23e8a26137b44f37e9a319313822c5b38d9c55796e756202eb46d64f1979d2b0",
    "utils.py": "c6d9260656a24d826128b68c95d0b7798106d04f4244a77f3b1856573f58e690",
}
_INITIALIZATION_LOCK = threading.Lock()


def build_superpoint(weights, **conf):
    """Build the fixed upstream SuperPoint implementation from local weights."""
    source = os.environ.get("MICROGLUE_LIGHTGLUE_DIR")
    if source:
        source = str(Path(source).expanduser().resolve())
        if source not in sys.path:
            sys.path.insert(0, source)
    spec = importlib.util.find_spec("lightglue")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(
            "Official LightGlue is required for SuperPoint. Clone "
            "https://github.com/cvg/LightGlue and check out " + _LIGHTGLUE_REVISION +
            "; install it or set MICROGLUE_LIGHTGLUE_DIR to the checkout directory."
        )
    package = Path(next(iter(spec.submodule_search_locations)))
    for filename, expected in _EXPECTED_HASHES.items():
        source_file = package / filename
        try:
            content = source_file.read_text(encoding="utf-8").replace("\r\n", "\n")
        except OSError as exc:
            raise ImportError(f"Missing official LightGlue file: {source_file}") from exc
        actual = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if actual != expected:
            raise ImportError(
                f"Unsupported LightGlue source: {source_file}. Check out revision "
                f"{_LIGHTGLUE_REVISION}; the expected file hash did not match."
            )
    path = Path(weights).expanduser() if weights else None
    if path is None or not path.is_file():
        raise FileNotFoundError(f"SuperPoint local checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    module = importlib.import_module("lightglue.superpoint")

    class LocalSuperPoint(module.SuperPoint):
        @property
        def device(self):
            return next(self.parameters()).device

    # The pinned upstream constructor invokes torch.hub; intercept only its
    # initialization so the configured checkpoint is used without a download.
    with _INITIALIZATION_LOCK:
        original_loader = torch.hub.load_state_dict_from_url
        owner_thread = threading.get_ident()

        def load_local_for_owner(*args, **kwargs):
            if threading.get_ident() == owner_thread:
                return state
            return original_loader(*args, **kwargs)

        with patch.object(torch.hub, "load_state_dict_from_url", load_local_for_owner):
            return LocalSuperPoint(**conf)
