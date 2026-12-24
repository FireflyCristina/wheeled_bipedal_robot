"""A run's immutable configuration is read by both the main and spawned workers."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class TravelConfig:
    speed_limit: float = .35
    reference: str = ""
    measured: bool = False
    turn_bonus: float = .16
    lean_bonus: float = .10
    lr: float = 8e-5
    reset_value: bool = False
    rank_completion: bool = False
    parameters_sha256: str = ""


path = Path(__file__).with_name("travel_config.json")
settings = TravelConfig(**json.loads(path.read_text())) if path.exists() else TravelConfig()
