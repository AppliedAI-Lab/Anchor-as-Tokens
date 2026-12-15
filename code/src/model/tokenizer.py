import torch 
from torch import nn
import numpy as np

class Time2TokenPerNode(nn.Module):
    def __init__(self, sample_len, features, emb_dim, tim_dim, num_tokens=6, dropout=0.1,
                 drop_token_idx: int = -1):
        super(Time2TokenPerNode, self).__init__()
        self.sample_len = sample_len
        self.features = features
        self.emb_dim = emb_dim

        self.drop_token_idx = drop_token_idx
        
        self.trend_conv_short = nn.Conv1d(features, emb_dim // 2, kernel_size=3, padding=1)
        self.trend_conv_long = nn.Conv1d(features, emb_dim // 2, kernel_size=7, padding=3)
        self.trend_fc = nn.Linear(emb_dim, emb_dim)
        
        self.season_conv1 = nn.Conv1d(features, emb_dim // 3, kernel_size=2, padding=1)
        self.season_conv2 = nn.Conv1d(features, emb_dim // 3, kernel_size=4, padding=2)
        self.season_conv3 = nn.Conv1d(features, emb_dim - 2*(emb_dim // 3), kernel_size=6, padding=3)
        self.season_fc = nn.Linear(emb_dim, emb_dim)
        
        # hidden = emb_dim (không phải emb_dim*2): nhánh residual chỉ nhận T*F + tim_dim
        # đầu vào (~140 chiều với PEMS), hidden 2x emb_dim là dư thừa và là layer đắt thứ hai
        # của tokenizer. Hạ xuống emb_dim tiết kiệm ~102K params ở token_dim=256.
        self.residual_fc = nn.Sequential(
            nn.Linear(sample_len * features + tim_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim)
        )
        
        grad_input_dim = (sample_len - 1) * features + (sample_len - 2) * features + tim_dim
        self.grad_fc = nn.Sequential(
            nn.Linear(grad_input_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
        
        num_stats = 6
        self.stats_fc = nn.Sequential(
            nn.Linear(features * num_stats + tim_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
        
        self.attn_query = nn.Linear(tim_dim, emb_dim)
        self.attn_key = nn.Linear(features, emb_dim)
        self.attn_value = nn.Linear(features, emb_dim)
        self.attn_fc = nn.Linear(emb_dim, emb_dim)
        
        self.ln = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, te, mask=None):
        B, N, TF = x.shape
        x = x.view(B, N, self.sample_len, self.features) 
        
        x = x.view(B * N, self.sample_len, self.features) 
        
        te_expanded = te[:, -1, :].unsqueeze(1).expand(-1, N, -1)  
        te_flat = te_expanded.reshape(B * N, -1)  
        
        x_t = x.transpose(1, 2)  
        
        trend_short = self.trend_conv_short(x_t) 
        trend_long = self.trend_conv_long(x_t)    
        trend_combined = torch.cat([trend_short.mean(dim=-1), trend_long.mean(dim=-1)], dim=-1)
        trend_token = self.trend_fc(trend_combined)  # (B*N, emb_dim)
        
        season1 = self.season_conv1(x_t)[:, :, :self.sample_len].max(dim=-1)[0]
        season2 = self.season_conv2(x_t)[:, :, :self.sample_len].max(dim=-1)[0]
        season3 = self.season_conv3(x_t)[:, :, :self.sample_len].max(dim=-1)[0]
        season_combined = torch.cat([season1, season2, season3], dim=-1)
        season_token = self.season_fc(season_combined)  # (B*N, emb_dim)
        
        x_flat = x.reshape(B * N, -1)  # (B*N, T*F)
        residual_input = torch.cat([x_flat, te_flat], dim=1)
        residual_token = self.residual_fc(residual_input)  # (B*N, emb_dim)
        
        grad1 = (x[:, 1:, :] - x[:, :-1, :]).reshape(B * N, -1)  # (B*N, (T-1)*F)
        grad2 = (x[:, 2:, :] - 2*x[:, 1:-1, :] + x[:, :-2, :]).reshape(B * N, -1)  # (B*N, (T-2)*F)
        grad_input = torch.cat([grad1, grad2, te_flat], dim=1)
        grad_token = self.grad_fc(grad_input)  # (B*N, emb_dim)
        
        x_min = x.min(dim=1)[0]      # (B*N, F)
        x_max = x.max(dim=1)[0]      # (B*N, F)
        x_mean = x.mean(dim=1)       # (B*N, F)
        x_std = x.std(dim=1)         # (B*N, F)
        x_centered = x - x_mean.unsqueeze(1)
        x_skew = (x_centered ** 3).mean(dim=1) / (x_std ** 3 + 1e-8)
        x_kurt = (x_centered ** 4).mean(dim=1) / (x_std ** 4 + 1e-8) - 3
        
        stats_combined = torch.cat([x_min, x_max, x_mean, x_std, x_skew, x_kurt, te_flat], dim=1)
        stats_token = self.stats_fc(stats_combined)  # (B*N, emb_dim)
        
        query = self.attn_query(te_flat).unsqueeze(1)  # (B*N, 1, emb_dim)
        key = self.attn_key(x)      # (B*N, T, emb_dim)
        value = self.attn_value(x)  # (B*N, T, emb_dim)
        
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / (self.emb_dim ** 0.5)  # (B*N, 1, T)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_weights, value).squeeze(1)  # (B*N, emb_dim)
        attn_token = self.attn_fc(attn_out)  # (B*N, emb_dim)
        
        tokens = torch.stack([
            trend_token,    # 0: Long-term patterns
            season_token,   # 1: Periodic patterns
            residual_token, # 2: Global context
            grad_token,     # 3: Rate of change
            stats_token,    # 4: Statistical summary
            attn_token      # 5: Attention-weighted summary
        ], dim=1)  # (B*N, 6, emb_dim)
        
        if self.drop_token_idx >= 0:
            tokens[:, self.drop_token_idx, :] = 0.0
        
        tokens = self.dropout(tokens)
        tokens = self.ln(tokens)
        
        # Reshape back to (B, N, 6, emb_dim)
        tokens = tokens.view(B, N, 6, self.emb_dim)
        
        return tokens


class Node2Token(nn.Module):
    def __init__(self, sample_len, features, node_emb_dim, emb_dim, tim_dim, dropout, use_node_embedding):
        super().__init__()

        in_features = sample_len * features

        self.use_node_embedding = use_node_embedding

        state_features = tim_dim
        if use_node_embedding:
            state_features += node_emb_dim

        # Node feature embedding
        self.fc1 = nn.Sequential(
            nn.Linear(in_features, emb_dim),
        )

        # State embedding (time + node_emb)
        hidden_size = node_emb_dim
        self.state_fc = nn.Sequential(
            nn.Linear(state_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )

        self.ln = nn.LayerNorm(emb_dim)

    def forward(self, x, te, ne):
        # x: (B, N, T*F)   te: (B, T, tim_dim)   ne: (N, node_emb_dim)
        B, N, TF = x.shape

        x = self.fc1(x) 

        state = te[:, -1:, :].repeat(1, N, 1)

        if self.use_node_embedding:
            ne = ne.unsqueeze(0).repeat(B, 1, 1)
            state = torch.concat((state, ne), dim=-1)

        state = self.state_fc(state)

        # Combine
        out = x + state
        out = self.ln(out)

        return out
