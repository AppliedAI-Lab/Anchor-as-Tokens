import torch
from torch import nn

from utils.utils import topological_sort
from model.sandglassAttn import SAG
from model.embedding import TimeEmbedding, NodeEmbedding
from model.tokenizer import Node2Token, Time2TokenPerNode


# ===================== SPATIAL ANCHOR LOSS (paper Eq. 21-22) =====================
#   delta_in  = X^c - A^h_spa          delta_out = Y_hat - A^f_spa
#   L_anc = lambda_anc * sigma_Y * mean_{b,n} | RMS_t(delta_in) - RMS_t(delta_out) |
#
# All four tensors live in the scaled (z-score) space: X^c and both anchors come scaled
# from the data layer and `out` is the prediction before inverse_transform. L_pred, in
# contrast, is an MAE in the raw space (main.py inverse-transforms the prediction first),
# so its gradient w.r.t. `out` is sigma_Y times larger. Multiplying by sigma_Y
# (`pred_scale`) expresses L_anc in forecast units, so lambda_anc means "fraction of
# L_pred" and transfers across datasets. The anchors are fixed targets: the gradient
# flows only through Y_hat.

def rms_norm(v, eps=1e-6):
    """(B, N, T, F) -> (B, N): root mean square over time (and features)."""
    return v.pow(2).mean(dim=(-2, -1)).clamp_min(eps).sqrt()


def spatial_anchor_loss(d_in, d_out, eps=1e-6):
    """mean_{b,n} | RMS_t(d_out) - RMS_t(d_in) |."""
    return (rms_norm(d_out, eps) - rms_norm(d_in, eps)).abs().mean()


class DecodingLayer(nn.Module):
    def __init__(self, emb_dim, output_dim):
        super(DecodingLayer, self).__init__()
        hidden_size = (emb_dim + output_dim) * 2 // 3

        self.fc = nn.Sequential(
            nn.Linear(emb_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x):
        return self.fc(x)


class STAaT(nn.Module):
    """ST-AaT (paper Fig. 2, Algorithm 1).

    current stream X^c and spatial-anchor stream A^h_spa
      -> shared MFTT (6 factor tokens per node)  + spatial tokenizer (node/time priors)
      -> shared token compression E (N -> M tokens)
      -> [Z^spa_enc || Z^c_enc] -> frozen GPT-2 (causal: current tokens attend to anchor tokens)
      -> last M tokens -> decompression D + residual + LayerNorm -> MLP head
    """

    def __init__(self, basemodel: nn.Module, sample_len: int, output_len: int,
                 input_dim: int, output_dim: int,
                 node_emb_dim: int,
                 sag_dim: int, sag_tokens: int,
                 dropout: float, adj_mx=None, dis_mx=None,
                 use_node_embedding: bool = True,
                 use_time_token: bool = True,
                 use_anchor_spa: bool = True,
                 anchor_loss_weight: float = 0.05,
                 pred_scale: float = 1.0,
                 t_dim: int = 64, trunc_k: int = 64,
                 ablation_drop_token: int = -1, steps_per_day: int = 288,
                 token_dim: int = 256,
                 eps: float = 1e-6):
        super(STAaT, self).__init__()

        self.basemodel = basemodel
        self.sample_len = sample_len
        self.output_len = output_len
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_node_embedding = use_node_embedding
        self.use_time_token = use_time_token
        self.sag_tokens = sag_tokens
        self.use_anchor_spa = use_anchor_spa
        self.anchor_loss_weight = anchor_loss_weight
        self.pred_scale = pred_scale          # sigma_Y: std of the output channel(s)
        self.eps = eps

        self.topological_sort_node = True

        self.emb_dim = basemodel.dim          # PLM width (768 for GPT-2)
        self.token_dim = token_dim            # tokenizer / spatial-token width
        self.sag_dim = sag_dim
        tim_dim = t_dim * 2                   # [day-of-week | time-of-day]
        self.setadj(adj_mx, dis_mx)

        # ===== Multi-factor Temporal Tokenizer (MFTT) =====
        self.time_tokenizer = Time2TokenPerNode(
            sample_len=sample_len,
            features=input_dim,
            emb_dim=self.token_dim,
            tim_dim=tim_dim,
            dropout=dropout,
            drop_token_idx=ablation_drop_token
        )

        # ===== Spatial tokenizer =====
        if use_time_token:
            self.node_tokenizer = Node2Token(
                sample_len=6,                  # 6 factor tokens from the MFTT
                features=self.token_dim,
                node_emb_dim=node_emb_dim,
                emb_dim=self.token_dim,
                tim_dim=tim_dim,
                dropout=dropout,
                use_node_embedding=use_node_embedding
            )
        else:
            # ablation "w/o MFTT": a single projection of the raw window
            self.node_tokenizer = Node2Token(
                sample_len=sample_len,
                features=input_dim,
                node_emb_dim=node_emb_dim,
                emb_dim=self.token_dim,
                tim_dim=tim_dim,
                dropout=dropout,
                use_node_embedding=use_node_embedding
            )

        self.node_embedding = NodeEmbedding(adj_mx=adj_mx, node_emb_dim=node_emb_dim, k=trunc_k, dropout=dropout)
        self.time_embedding = TimeEmbedding(t_dim=t_dim, steps_per_day=steps_per_day)

        # ===== Token compression E / decompression D (Appendix E) =====
        self.sag = SAG(sag_dim=sag_dim,
                       sag_tokens=sag_tokens,
                       emb_dim=self.emb_dim,
                       token_dim=self.token_dim,
                       sample_len=sample_len,
                       features=input_dim,
                       dropout=dropout)

        # projection of the compressed tokens to the PLM width
        self.enc_proj = nn.Linear(sag_dim, self.emb_dim)
        self.enc_ln = nn.LayerNorm(self.emb_dim)

        self.out_mlp = DecodingLayer(emb_dim=self.token_dim, output_dim=output_dim * output_len)
        self.layer_norm = nn.LayerNorm(self.token_dim)

    def _tokenize(self, v, te, ne, B, N):
        """(B, N, T*F) -> (B, N, token_dim), in topological node order. Shared by both streams."""
        if self.use_time_token:
            t = self.time_tokenizer(v, te).view(B, N, -1)   # (B, N, 6*token_dim)
        else:
            t = v                                            # (B, N, sample_len*input_dim)
        t = self.node_tokenizer(t, te, ne)                   # (B, N, token_dim)
        if self.topological_sort_node:
            t = t[:, self.node_order, :]
        return t

    def forward(self, x: torch.FloatTensor,
                spa_anchor: torch.FloatTensor,
                ya_spa: torch.FloatTensor,
                timestamp: torch.Tensor):
        """x, spa_anchor: (B, N, Th*F) scaled;  ya_spa: (B, N, Tf*F) scaled;  timestamp: (B, Th+Tf, 5).

        Returns the scaled prediction (B, N, Tf*output_dim) and the list of auxiliary losses
        (structural loss terms + spatial anchor loss) that main.py adds to L_pred.
        """
        B, N, TF = x.shape
        other_loss = []

        te, _ = self.time_embedding(timestamp[:, :self.sample_len, :])   # E_T: (B, Th, 2*t_dim)
        ne = self.node_embedding()                                       # E_N: (N, node_emb_dim)

        # ===== current stream =====
        tok_x = self._tokenize(x, te, ne, B, N)            # Z^c_st
        z_x, attn_x = self.sag.encode(tok_x)               # Z^c_enc: (B, M, sag_dim)
        other_loss += self._structural_losses(attn_x)

        # ===== spatial-anchor stream (shared tokenizer and compressor) =====
        parts = []
        if self.use_anchor_spa:
            tok_spa = self._tokenize(spa_anchor, te, ne, B, N)
            z_spa, attn_spa = self.sag.encode(tok_spa)     # Z^spa_enc
            other_loss += self._structural_losses(attn_spa)
            parts.append(z_spa)
        parts.append(z_x)

        # Z_fused = [Z^spa_enc || Z^c_enc]: the current tokens come last so that GPT-2's
        # causal attention lets them condition on the anchor tokens.
        st_embedding = self.enc_ln(self.enc_proj(torch.concat(parts, dim=1)))

        # ===== PLM =====
        hidden_state = self.basemodel(st_embedding)

        # read out the last M tokens (current stream)
        s_state = hidden_state[:, -self.sag_tokens:, :]

        # ===== projection: D(Z^c_plm, Z^c_st) + Z^c_st -> LayerNorm -> MLP =====
        s_state = self.sag.decode(s_state, tok_x)          # (B, N, token_dim)
        s_state = s_state + tok_x

        if self.topological_sort_node:
            s_state = s_state[:, self.node_order_rev, :]

        s_state = self.layer_norm(s_state)
        out = self.out_mlp(s_state)

        # ===== spatial anchor loss =====
        if self.use_anchor_spa and self.anchor_loss_weight > 0:
            x_in = x.view(B, N, self.sample_len, self.input_dim)[..., :self.output_dim]
            y_hat = out.view(B, N, self.output_len, self.output_dim)
            a_in = spa_anchor.view(B, N, self.sample_len, self.input_dim)[..., :self.output_dim]
            a_out = ya_spa.view(B, N, self.output_len, self.output_dim)
            other_loss.append(self.anchor_loss_weight * self.pred_scale *
                              spatial_anchor_loss(x_in - a_in, y_hat - a_out, self.eps))

        return out, other_loss

    def _structural_losses(self, attn_weights):
        """L_struc = L_topo + L_dir on the compression attention weights (paper Eq. 19-20)."""
        losses = []
        if attn_weights is not None:
            scale = attn_weights.sum(dim=1)    # (B, N): per-node affinity summed over tokens
            sag_score = torch.einsum('bmn,bhn->bhm', self.adj_norm[None, :, :], attn_weights)
            # topological alignment term: w^T (I - A_hat) w
            losses.append(-((sag_score * attn_weights - attn_weights * attn_weights)).sum(dim=2).mean() * 10)
            # Dirichlet regulariser: negative log-likelihood of the normalised node affinities
            dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
            losses.append(-dirichlet.log_prob(torch.softmax(scale, dim=-1)).sum())
        return losses

    def grad_state_dict(self):
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        return {name: param.detach() for name, param in self.state_dict().items() if name in trainable}

    def save(self, path: str):
        torch.save(self.grad_state_dict(), path)

    def load(self, path: str):
        self.load_state_dict(torch.load(path), strict=False)

    def params_num(self):
        """(total_params, total_trainable_params), parameters only (no buffers)."""
        total_params = sum(p.numel() for p in self.parameters())
        total_trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, total_trainable_params

    def params_report(self):
        """Per-block parameter table, sorted by trainable parameters."""
        rows = []
        for name, module in self.named_children():
            tot = sum(p.numel() for p in module.parameters())
            tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
            rows.append((name, tot, tr))
        rows.sort(key=lambda r: (-r[2], -r[1]))
        total, trainable = self.params_num()

        lines = ["=" * 54, f"{'block':<22}{'total':>16}{'trainable':>16}", "-" * 54]
        lines += [f"{n:<22}{t:>16,}{r:>16,}" for n, t, r in rows]
        lines += ["-" * 54, f"{'TOTAL':<22}{total:>16,}{trainable:>16,}", "=" * 54]
        return "\n".join(lines)

    def setadj(self, adj_mx, dis_mx):
        self.adj_mx = torch.tensor(adj_mx, dtype=torch.float32).cuda()
        self.dis_mx = torch.tensor(dis_mx, dtype=torch.float32).cuda()
        self.d_mx = self.adj_mx.sum(dim=1)

        N = self.adj_mx.shape[0]

        # symmetric-normalised adjacency with self-loops for the topological term (Eq. 20):
        # A_hat = D~^{-1/2} (A + I) D~^{-1/2}
        A_tilde = self.adj_mx + torch.eye(N, dtype=torch.float32, device=self.adj_mx.device)
        deg_tilde = A_tilde.sum(dim=1)
        d_inv_sqrt = torch.pow(deg_tilde, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        self.adj_norm = d_inv_sqrt.unsqueeze(1) * A_tilde * d_inv_sqrt.unsqueeze(0)

        # Dirichlet concentration, larger for high-degree nodes
        self.alpha = torch.tensor([1.05] * N, dtype=torch.float32).cuda() + torch.softmax(self.d_mx, dim=0) * 5

        self.node_order, self.node_order_rev = topological_sort(adj_mx)
