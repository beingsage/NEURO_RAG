from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class V3Config:
    sql_dim: int = 64
    graph_dim: int = 64
    text_dim: int = 64
    context_dim: int = 16
    dg_dim: int = 256
    dg_sparsity: float = 0.05
    ca3_dim: int = 256
    ca3_sparsity: float = 0.05
    payload_dims: tuple[tuple[str, int], ...] = (
        ("sql", 16),
        ("graph", 16),
        ("text", 16),
        ("episodic", 16),
    )
    seed: int = 42
    enable_recurrence: bool = False
    evidence_weight: float = 4.0
    observation_noise_variance: float = 1.0
    observation_sign_flip_probability: float = 0.15
    recurrent_steps: int = 8
    learning_rate: float = 1.0
    ca1_acquisition: str = "rls_full"
    ca1_regularization: float = 1e-12
    ca1_block_size: int = 16
    ca3_completion_regularization: float = 1e-3
    ca3_completion_method: str = "linear"
    ca3_completion_feature_scale: float = 2.0
    ca3_corruption_likelihood: str = "independent"
    reliability_threshold: float = 0.5
    recall_threshold: float = 0.15
    ambiguity_threshold: float = 0.10

    def __post_init__(self) -> None:
        if min(self.sql_dim, self.graph_dim, self.text_dim, self.dg_dim, self.ca3_dim) < 1 or self.context_dim < 0:
            raise ValueError("modality, DG and CA3 dimensions must be positive; context_dim nonnegative")
        if not 0.0 < self.dg_sparsity <= 1.0 or not 0.0 < self.ca3_sparsity <= 1.0:
            raise ValueError("sparsity values must be in (0, 1]")
        if self.recurrent_steps < 0 or self.learning_rate <= 0:
            raise ValueError("recurrent_steps must be nonnegative and learning_rate positive")
        if (
            not self.observation_noise_variance > 0
            or not 0.0 <= self.observation_sign_flip_probability < 0.5
        ):
            raise ValueError("observation_noise_variance must be positive")
        if self.ca1_acquisition not in {
            "nlms", "rls_full", "rls_diagonal", "rls_block", "rls_sparse_eligibility"
        }:
            raise ValueError("unsupported CA1 acquisition method")
        if (
            self.ca1_regularization <= 0.0
            or self.ca1_block_size < 1
            or self.ca3_completion_regularization <= 0.0
        ):
            raise ValueError("CA1/CA3 regularization and CA1 block size must be positive")
        if self.ca3_completion_feature_scale <= 0.0:
            raise ValueError("CA3 completion feature scale must be positive")
        if self.ca3_completion_method not in {
            "linear",
            "random_features",
            "sparse_competitive",
            "precompetition_dg",
            "ec_mask_aware",
        }:
            raise ValueError("unsupported CA3 completion method")
        if self.ca3_corruption_likelihood not in {"independent", "fixed_count"}:
            raise ValueError("unsupported CA3 corruption likelihood")
        if not 0.0 <= self.reliability_threshold <= 1.0:
            raise ValueError("reliability_threshold must be in [0, 1]")
        if any(size < 1 for _, size in self.payload_dims):
            raise ValueError("payload dimensions must be positive")

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["payload_dims"] = [list(item) for item in self.payload_dims]
        return result

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "V3Config":
        data = dict(values)
        if "payload_dims" in data:
            data["payload_dims"] = tuple((str(k), int(v)) for k, v in data["payload_dims"])
        return cls(**data)
