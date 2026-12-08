from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SubsystemInfo:
    key: str
    title: str
    disease: str
    modality: str
    family: str
    model: str
    inputs: str
    classes: tuple[str, ...]
    icon: str
    url_path: str
    model_files: tuple[Path, ...]
    notebook: Path
    source: str
    page_title: str
    kind: str = "clinical"  # input data type: clinical, mri or ct
    summary: str = ""

    @property
    def model_ready(self) -> bool:
        return all(path.is_file() for path in self.model_files)
