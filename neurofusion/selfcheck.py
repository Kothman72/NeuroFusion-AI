"""End-to-end health check: load every model and run one real prediction through each subsystem.

Usage:  python -m neurofusion.selfcheck
"""

import io
import sys
import time

import numpy as np
from PIL import Image

from neurofusion.subsystems import MODULES, epilepsy, stroke_clinical


def synthetic_image(size: int = 256, seed: int = 0) -> bytes:
    """A noisy gradient image, enough to exercise preprocessing and inference."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(0, 255, size, dtype=np.float32)[None, :].repeat(size, axis=0)
    pixels = np.clip(gradient + rng.normal(0, 20, (size, size)), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def check(key: str):
    """Run a smoke prediction for one subsystem and return the Prediction."""
    if key == "epilepsy":
        return epilepsy.predict(epilepsy.default_values())
    if key == "stroke_clinical":
        return stroke_clinical.predict(stroke_clinical.default_patient())
    return MODULES[key].predict(synthetic_image())


def run_all() -> list[dict]:
    rows = []
    for key, module in MODULES.items():
        start = time.perf_counter()
        try:
            prediction = check(key)
            rows.append(
                {
                    "key": key,
                    "title": module.INFO.title,
                    "ok": True,
                    "label": prediction.label,
                    "score": prediction.score,
                    "seconds": time.perf_counter() - start,
                    "error": "",
                }
            )
        except Exception as exc:  # report every failure instead of stopping at the first
            rows.append(
                {
                    "key": key,
                    "title": module.INFO.title,
                    "ok": False,
                    "label": "",
                    "score": float("nan"),
                    "seconds": time.perf_counter() - start,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return rows


def main() -> int:
    rows = run_all()
    for row in rows:
        status = "OK  " if row["ok"] else "FAIL"
        detail = f"{row['label']} ({row['score']:.3f})" if row["ok"] else row["error"]
        print(f"[{status}] {row['title']:<34} {row['seconds']:6.1f}s  {detail}")
    return 0 if all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
