"""Export the subsystem registry to web/data/modules.json for the Node.js portal.

The portal never imports Python: this manifest is its single source of truth for module titles,
classes and model files, so adding a subsystem to neurofusion.subsystems shows up in the portal
after re-running this script.

Usage:  python scripts/export_manifest.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "web" / "data" / "modules.json"


def main() -> None:
    from neurofusion.subsystems import MODULES

    modules = []
    for key, module in MODULES.items():
        info = module.INFO
        modules.append(
            {
                "key": key,
                "title": info.title,
                "summary": info.summary,
                "disease": info.disease,
                "modality": info.modality,
                "family": info.family,
                "kind": info.kind,
                "model": info.model,
                "inputs": info.inputs,
                "classes": list(info.classes),
                "path": info.url_path,
                "modelFiles": [p.relative_to(ROOT).as_posix() for p in info.model_files],
                "source": info.source,
            }
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"modules": modules}, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(modules)} modules)")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
