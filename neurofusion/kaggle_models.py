"""Download trained models from Kaggle notebook outputs (shared by all deep-learning subsystems).

Credentials are read from the environment / the project's ``.env`` file:
``KAGGLE_API_TOKEN`` or ``KAGGLE_USERNAME`` + ``KAGGLE_KEY``. On Streamlit Community Cloud the same
names may be provided through Streamlit secrets. The kaggle package is imported lazily because it
authenticates on import.
"""

import os
import re
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from neurofusion.paths import ROOT

_SECRET_NAMES = ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")


def configure_credentials() -> None:
    load_dotenv(ROOT / ".env")
    try:
        import streamlit as st

        for name in _SECRET_NAMES:
            for candidate in (name, name.lower()):
                if candidate in st.secrets:
                    os.environ[name] = str(st.secrets[candidate]).strip()
                    break
    except Exception:
        pass
    if os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_API_TOKEN"].strip()


def find_local(model_dir: Path, filename: str) -> Path | None:
    direct = model_dir / filename
    if direct.is_file():
        return direct
    return next((p for p in model_dir.rglob(filename) if p.is_file()), None)


def download_kernel_file(kernel: str, filename: str, model_dir: Path) -> Path:
    """Fetch ``filename`` from the output of a Kaggle notebook once and return its local path."""
    existing = find_local(model_dir, filename)
    if existing:
        return existing

    configure_credentials()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except (Exception, SystemExit) as exc:
        raise RuntimeError(
            "Kaggle authentication failed. Set KAGGLE_API_TOKEN (or KAGGLE_USERNAME and "
            "KAGGLE_KEY) in the .env file, or save your credentials in the .kaggle folder "
            "of your user profile."
        ) from exc

    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / filename
    # Download into a temporary folder so an interrupted run never leaves a partial model.
    with tempfile.TemporaryDirectory(dir=model_dir) as directory:
        api.kernels_output(
            kernel,
            path=directory,
            file_pattern=rf"(^|/){re.escape(filename)}$",
        )
        matches = [m for m in Path(directory).rglob(filename) if m.is_file()]
        if len(matches) != 1 or matches[0].stat().st_size == 0:
            raise FileNotFoundError(
                f"Expected {filename} in the output of {kernel}. "
                "Check the notebook's latest saved run."
            )
        matches[0].replace(target)
    return target
