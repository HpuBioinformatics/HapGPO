import torch
import torch.nn as nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


class CandidateEdgeMLPExtractor(nn.Module):
    """
    Permutation-Equivariant Actor & Permutation-Invariant Critic over [K, F] candidate edges.
    Last feature channel obs[..., -1] is valid_flag (1.0 for valid candidate, 0.0 for padded).
    """

    def __init__(self, max_out_degree: int, feat_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.max_out_degree = max_out_degree
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim

        self.latent_dim_pi = max_out_degree
        self.latent_dim_vf = hidden_dim

        self.actor_edge_enc = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor_score_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.critic_edge_enc = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def _reshape_and_mask(self, features: torch.Tensor):
        bsz = features.shape[0]
        x = features.view(bsz, self.max_out_degree, self.feat_dim)
        valid = (x[:, :, -1] > 0.5).float()
        return x, valid

    @staticmethod
    def _masked_mean_max(h: torch.Tensor, valid: torch.Tensor):
        v_unsq = valid.unsqueeze(-1)
        valid_sum = valid.sum(dim=1, keepdim=True)
        has_valid = (valid_sum > 0.5).float()

        mean_ctx = (h * v_unsq).sum(dim=1) / valid_sum.clamp(min=1.0)
        h_masked = h.masked_fill(v_unsq < 0.5, -1e4)
        max_ctx = h_masked.max(dim=1).values * has_valid
        return mean_ctx, max_ctx

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        x, valid = self._reshape_and_mask(features)
        h = self.actor_edge_enc(x)
        mean_ctx, max_ctx = self._masked_mean_max(h, valid)

        ctx_mean = mean_ctx.unsqueeze(1).expand_as(h)
        ctx_max = max_ctx.unsqueeze(1).expand_as(h)
        pair = torch.cat([h, ctx_mean, ctx_max], dim=-1)

        logits = self.actor_score_head(pair).squeeze(-1)
        logits = logits.masked_fill(valid < 0.5, -1e4)
        return logits

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        x, valid = self._reshape_and_mask(features)
        hc = self.critic_edge_enc(x)
        mean_ctx, max_ctx = self._masked_mean_max(hc, valid)
        return self.critic_head(torch.cat([mean_ctx, max_ctx], dim=-1))

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)


class MaskableCandidateEdgePolicy(MaskableActorCriticPolicy):
    """
    SB3 MaskablePPO-compatible policy with exact permutation equivariance over candidate edges.
    """

    def __init__(self, observation_space, action_space, lr_schedule, hidden_dim: int = 128, **kwargs):
        self.max_out_degree = int(observation_space.shape[0])
        self.feat_dim = int(observation_space.shape[1])
        self.hidden_dim = int(hidden_dim)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = CandidateEdgeMLPExtractor(
            max_out_degree=self.max_out_degree,
            feat_dim=self.feat_dim,
            hidden_dim=self.hidden_dim,
        )

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )