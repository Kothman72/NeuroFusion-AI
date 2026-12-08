from dataclasses import asdict, dataclass, field


@dataclass
class Prediction:
    """Uniform result returned by every subsystem so results can be combined in one report."""

    module: str
    title: str
    label: str
    score: float
    score_name: str
    probabilities: dict[str, float]
    flagged: bool
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
