from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class V4Config:
    sql_dim: int = 16
    graph_dim: int = 16
    text_dim: int = 16
    context_dim: int = 8
    dg_dim: int = 128
    ca3_dim: int = 128
    k_min: int = 8
    k_max: int = 48
    spiking_dg: bool = True
    payload_dims: tuple[tuple[str, int], ...] = (("episodic", 8),)
    seed: int = 42
    rls_regularization: float = 1e-2
    ca3_evidence_weight: float = 0.5
    ca3_sparsity_weight: float = 0.01
    completion_steps: int = 8
    dg_duration_ms: float = 20.0
    dg_dt_ms: float = 0.1
    augmentation_noise: float = 0.05
    verifier_learning_rate: float = 0.05
    recall_support_threshold: float = 0.60
    maximum_evidence_error: float = 0.50
    minimum_observed_fraction: float = 0.50

    def __post_init__(self) -> None:
        if min(
            self.sql_dim,
            self.graph_dim,
            self.text_dim,
            self.dg_dim,
            self.ca3_dim,
            self.k_min,
            self.k_max,
        ) < 1:
            raise ValueError("dimensions and recruitment bounds must be positive")
        if self.context_dim < 0 or self.k_min > self.k_max or self.k_max > self.ca3_dim:
            raise ValueError("invalid context dimension or adaptive recruitment bounds")
        if self.rls_regularization <= 0.0 or self.ca3_evidence_weight < 0.0:
            raise ValueError("regularization must be positive and evidence weight nonnegative")
        if self.ca3_sparsity_weight < 0.0 or self.completion_steps < 0:
            raise ValueError("sparsity weight and completion steps must be nonnegative")
        if self.dg_duration_ms <= 0.0 or self.dg_dt_ms <= 0.0:
            raise ValueError("DG simulation duration and time step must be positive")
        if self.augmentation_noise < 0.0 or self.verifier_learning_rate <= 0.0:
            raise ValueError("augmentation noise must be nonnegative and verifier rate positive")
        if not 0.0 <= self.recall_support_threshold <= 1.0:
            raise ValueError("recall_support_threshold must be in [0, 1]")
        if not 0.0 <= self.minimum_observed_fraction <= 1.0:
            raise ValueError("minimum_observed_fraction must be in [0, 1]")
        if self.maximum_evidence_error < 0.0:
            raise ValueError("maximum_evidence_error must be nonnegative")
        if not self.payload_dims or any(size < 1 for _, size in self.payload_dims):
            raise ValueError("payload dimensions must be positive")
        if len({name for name, _ in self.payload_dims}) != len(self.payload_dims):
            raise ValueError("payload names must be unique")

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["payload_dims"] = [list(item) for item in self.payload_dims]
        return result

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "V4Config":
        data = dict(values)
        if "payload_dims" in data:
            data["payload_dims"] = tuple(
                (str(name), int(width)) for name, width in data["payload_dims"]
            )
        return cls(**data)
