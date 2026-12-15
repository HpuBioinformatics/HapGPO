import math
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False



def scatter_softmax(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """纯 PyTorch 分组 Softmax（兼容 AMP 混合精度，无需 torch_scatter）"""
    src_fp32 = src.float()
    max_val = torch.full((num_nodes, src_fp32.size(1)), -1e9, device=src.device, dtype=torch.float32)
    max_val.scatter_reduce_(0, index.unsqueeze(-1).expand_as(src_fp32), src_fp32, reduce="amax", include_self=True)
    exp_src = torch.exp(src_fp32 - max_val[index])
    denom = torch.zeros((num_nodes, src_fp32.size(1)), device=src.device, dtype=torch.float32)
    denom.index_add_(0, index, exp_src)
    return (exp_src / (denom[index] + 1e-12)).to(src.dtype)


@torch.no_grad()
def build_sparse_line_graph(edge_index: torch.Tensor, num_nodes: int, max_deg: int = 16):
    """
    向量化构建稀疏有向线图：
    - 线图节点 = 原图有向边 (0 ~ E-1)
    - rel=0 (Path 延续边): e1=(u->v) 连接到 e2=(v->w)
    - rel=1 (Compete 竞争边): e1=(u->v1) 连接到 e2=(u->v2), e1 != e2
    注：max_deg=16 可将 40k 节点子图的峰值临时显存严格控制在 ~80MB 以内
    """
    device = edge_index.device
    num_edges = edge_index.size(1)
    if num_edges == 0:
        empty = torch.empty((2, 0), dtype=torch.long, device=device)
        return empty, torch.empty((0,), dtype=torch.long, device=device)

    src, dst = edge_index[0], edge_index[1]

    out_edges = torch.full((num_nodes, max_deg), -1, dtype=torch.long, device=device)
    in_edges = torch.full((num_nodes, max_deg), -1, dtype=torch.long, device=device)

    out_deg = torch.bincount(src, minlength=num_nodes)
    in_deg = torch.bincount(dst, minlength=num_nodes)

    src_order = torch.argsort(src)
    src_sorted = src[src_order]
    src_starts = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    src_starts[1:] = torch.cumsum(out_deg, dim=0)
    out_slot = torch.arange(num_edges, device=device) - src_starts[src_sorted]
    valid_out = out_slot < max_deg
    out_edges[src_sorted[valid_out], out_slot[valid_out]] = src_order[valid_out]

    dst_order = torch.argsort(dst)
    dst_sorted = dst[dst_order]
    dst_starts = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    dst_starts[1:] = torch.cumsum(in_deg, dim=0)
    in_slot = torch.arange(num_edges, device=device) - dst_starts[dst_sorted]
    valid_in = in_slot < max_deg
    in_edges[dst_sorted[valid_in], in_slot[valid_in]] = dst_order[valid_in]

    e_in = in_edges.unsqueeze(2).expand(-1, -1, max_deg)
    e_out = out_edges.unsqueeze(1).expand(-1, max_deg, -1)
    path_mask = (e_in != -1) & (e_out != -1)
    path_src, path_dst = e_in[path_mask], e_out[path_mask]

    c_1 = out_edges.unsqueeze(2).expand(-1, -1, max_deg)
    c_2 = out_edges.unsqueeze(1).expand(-1, max_deg, -1)
    comp_mask = (c_1 != -1) & (c_2 != -1) & (c_1 != c_2)
    comp_src, comp_dst = c_1[comp_mask], c_2[comp_mask]

    line_src = torch.cat([path_src, comp_src], dim=0)
    line_dst = torch.cat([path_dst, comp_dst], dim=0)
    line_rel = torch.cat([
        torch.zeros_like(path_src),
        torch.ones_like(comp_src)
    ], dim=0)

    return torch.stack([line_src, line_dst], dim=0), line_rel


@torch.no_grad()
def compute_rwse(edge_index: torch.Tensor, num_nodes: int, steps: int = 16, num_probes: int = 32) -> torch.Tensor:
    """
    Hutchinson 随机探测计算 k=1..steps 步随机游走返回概率 (RWSE)
    显式关闭 autocast，强制在 FP32 下执行 sparse.mm
    """
    device = edge_index.device
    if edge_index.size(1) == 0:
        return torch.zeros((num_nodes, steps), device=device, dtype=torch.float32)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        row = torch.cat([edge_index[0], edge_index[1]], dim=0)
        col = torch.cat([edge_index[1], edge_index[0]], dim=0)
        deg = torch.bincount(row, minlength=num_nodes).float().clamp(min=1.0)
        val = 1.0 / deg[row]

        adj_t = torch.sparse_coo_tensor(
            torch.stack([row, col], dim=0), val, size=(num_nodes, num_nodes), dtype=torch.float32
        ).coalesce()

        gen = torch.Generator(device=device)
        gen.manual_seed(42)
        z0 = torch.randint(0, 2, (num_nodes, num_probes), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
        zk = z0
        rwse_list = []
        for _ in range(steps):
            zk = torch.sparse.mm(adj_t, zk)
            rwse_list.append((z0 * zk).mean(dim=1))

        return torch.stack(rwse_list, dim=-1)


@torch.no_grad()
def chain_guided_ordering(edge_index: torch.Tensor, num_nodes: int):
    """从低度端点 (Tips) 出发做链式 BFS 序列化，使同染色体主链保持 1D 连续"""
    device = edge_index.device
    src_cpu = edge_index[0].cpu().tolist()
    dst_cpu = edge_index[1].cpu().tolist()

    adj = [[] for _ in range(num_nodes)]
    deg = [0] * num_nodes
    for u, v in zip(src_cpu, dst_cpu):
        adj[u].append(v)
        adj[v].append(u)
        deg[u] += 1
        deg[v] += 1

    start_nodes = sorted(range(num_nodes), key=lambda i: deg[i])
    visited = [False] * num_nodes
    order = []

    for start in start_nodes:
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        while queue:
            curr = queue.popleft()
            order.append(curr)
            nbrs = adj[curr]
            if len(nbrs) > 2:
                nbrs = sorted(nbrs, key=lambda nxt: deg[nxt])
            for nxt in nbrs:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)

    order_tensor = torch.tensor(order, dtype=torch.long, device=device)
    inv_order = torch.empty_like(order_tensor)
    inv_order[order_tensor] = torch.arange(num_nodes, device=device)
    return order_tensor, inv_order



class RelationalLineGATv2Layer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.W_src = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(2)])
        self.W_dst = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(2)])
        self.attn_vec = nn.ParameterList([
            nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.05) for _ in range(2)
        ])

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, line_edge_index: torch.Tensor, line_rel: torch.Tensor) -> torch.Tensor:
        num_e = h.size(0)
        if line_edge_index.size(1) == 0:
            return self.norm2(h + self.ffn(h))

        src, dst = line_edge_index[0], line_edge_index[1]
        agg = torch.zeros_like(h)

        for rel_id in (0, 1):
            mask = (line_rel == rel_id)
            if not mask.any():
                continue
            r_src, r_dst = src[mask], dst[mask]

            q = self.W_dst[rel_id](h[r_dst]).view(-1, self.num_heads, self.head_dim)
            k = self.W_src[rel_id](h[r_src]).view(-1, self.num_heads, self.head_dim)

            e_score = (F.leaky_relu(q + k, 0.2) * self.attn_vec[rel_id]).sum(dim=-1)
            alpha = self.dropout(scatter_softmax(e_score, r_dst, num_e))

            msg = (k * alpha.unsqueeze(-1)).reshape(-1, self.hidden_dim)
            agg.index_add_(0, r_dst, msg.to(agg.dtype))

        h = self.norm1(h + self.dropout(self.out_proj(agg)))
        h = self.norm2(h + self.ffn(h))
        return h


class DirectedLineGATv2(nn.Module):
    """Score Predictor 独立骨干：局部边中心竞争 + 路径延续注意力"""
    def __init__(self, node_in_dim: int, edge_in_dim: int, hidden_dim: int = 128,
                 hidden_edge_scores: int = 64, nr_classes: int = 1,
                 num_layers: int = 4, num_heads: int = 4, dropout: float = 0.1, pred_dropout: float = 0.0):
        super().__init__()
        fused_in_dim = edge_in_dim + node_in_dim * 4
        self.input_encoder = nn.Sequential(
            nn.Linear(fused_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.layers = nn.ModuleList([
            RelationalLineGATv2Layer(hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_edge_scores),
            nn.GELU(),
            nn.Dropout(pred_dropout),
            nn.Linear(hidden_edge_scores, nr_classes),
        )

        nn.init.xavier_uniform_(self.head[-1].weight, gain=0.1)
        nn.init.constant_(self.head[-1].bias, -2.0)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        x_src, x_dst = x[src], x[dst]

        edge_feat = torch.cat([edge_attr, x_src, x_dst, x_src - x_dst, x_src * x_dst], dim=-1)
        h = self.input_encoder(edge_feat)
        line_edge_index, line_rel = build_sparse_line_graph(edge_index, num_nodes=x.size(0), max_deg=16)

        for layer in self.layers:
            h = layer(h, line_edge_index, line_rel)

        return h

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, edge_index, edge_attr))



class DirGINELayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1):
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.mlp_fwd = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.mlp_bwd = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.merge = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        e_emb = self.edge_proj(edge_attr)

        msg_fwd = F.relu(x[src] + e_emb)
        agg_fwd = torch.zeros_like(x)
        agg_fwd.index_add_(0, dst, msg_fwd.to(agg_fwd.dtype))
        h_fwd = self.mlp_fwd(x + agg_fwd)

        msg_bwd = F.relu(x[dst] + e_emb)
        agg_bwd = torch.zeros_like(x)
        agg_bwd.index_add_(0, src, msg_bwd.to(agg_bwd.dtype))
        h_bwd = self.mlp_bwd(x + agg_bwd)

        out = self.merge(torch.cat([h_fwd, h_bwd], dim=-1))
        return self.norm(x + self.dropout(out))


class BiMambaBlock(nn.Module):
    def __init__(self, hidden_dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        if not HAS_MAMBA:
            raise ImportError("mamba-ssm not found. Install via: pip install mamba-ssm causal-conv1d")
        self.mamba_fwd = Mamba(d_model=hidden_dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=hidden_dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        out_fwd = self.mamba_fwd(seq_x.contiguous())
        rev_in = torch.flip(seq_x, dims=[1]).contiguous()
        out_bwd = torch.flip(self.mamba_bwd(rev_in), dims=[1]).contiguous()
        fused = self.out_proj(torch.cat([out_fwd, out_bwd], dim=-1))
        return self.norm(seq_x + self.dropout(fused))


class GraphMambaCut(nn.Module):
    """Cut Predictor 独立骨干：RWSE + 局部 Dir-GINE + 全局双向 Mamba"""
    def __init__(self, node_in_dim: int, edge_in_dim: int, hidden_dim: int = 128,
                 hidden_edge_scores: int = 64, nr_classes: int = 1,
                 rwse_steps: int = 16, local_layers: int = 3, mamba_layers: int = 3,
                 dropout: float = 0.1, pred_dropout: float = 0.0):
        super().__init__()
        self.rwse_steps = rwse_steps
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim + rwse_steps, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_encoder = nn.Linear(edge_in_dim, hidden_dim)

        self.local_blocks = nn.ModuleList([
            DirGINELayer(hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(local_layers)
        ])
        self.mamba_blocks = nn.ModuleList([
            BiMambaBlock(hidden_dim, dropout=dropout)
            for _ in range(mamba_layers)
        ])

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 1, hidden_edge_scores),
            nn.LayerNorm(hidden_edge_scores),
            nn.GELU(),
            nn.Dropout(pred_dropout),
            nn.Linear(hidden_edge_scores, nr_classes),
        )

        nn.init.xavier_uniform_(self.head[-1].weight, gain=0.01)
        nn.init.constant_(self.head[-1].bias, -math.log((1.0 - 0.02) / 0.02))

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        rwse = compute_rwse(edge_index, num_nodes, steps=self.rwse_steps).to(x.dtype)

        h = self.node_encoder(torch.cat([x, rwse], dim=-1))
        e_emb = self.edge_encoder(edge_attr)

        for block in self.local_blocks:
            h = block(h, edge_index, e_emb)

        order, inv_order = chain_guided_ordering(edge_index, num_nodes)
        seq_h = h[order].unsqueeze(0)
        for m_block in self.mamba_blocks:
            seq_h = m_block(seq_h)
        h_global = seq_h.squeeze(0)[inv_order]

        src, dst = edge_index[0], edge_index[1]
        seq_jump = (inv_order[src] - inv_order[dst]).abs().to(x.dtype).unsqueeze(-1) / max(num_nodes, 1)

        edge_repr = torch.cat([
            h_global[src],
            h_global[dst],
            (h_global[src] - h_global[dst]).abs(),
            e_emb,
            seq_jump,
        ], dim=-1)

        return edge_repr

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, edge_index, edge_attr))



class GAMModel(nn.Module):
    """
    GAM (GATv2 + Mamba) 双分支图模型（兼容原 SymGatedGCNModel 接口）：
    - 保持 __init__ 参数签名与 forward(graph, x, e_) 返回值完全兼容
    - 支持 arch_mode：
        * 'dual'         : 完整异构双分支 (DirectedLineGATv2 + GraphMambaCut，零参数共享)
        * 'linegat_only' : 同构单骨干消融 A (纯 DirectedLineGATv2 共享骨干 + 双头)
        * 'mamba_only'   : 同构单骨干消融 B (纯 GraphMambaCut 共享骨干 + 双头)
    """
    def __init__(self, node_features, edge_features, hidden_features, hidden_edge_features, num_layers,
                 hidden_edge_scores, nb_pos_enc, nr_classes=1, dropout=None, pred_dropout=0,
                 norm='layer', arch_mode='dual'):
        super().__init__()
        assert arch_mode in ('dual', 'linegat_only', 'mamba_only'), f"Unknown arch_mode: {arch_mode}"
        self.arch_mode = arch_mode

        drop = 0.0 if dropout is None else float(dropout)
        pred_drop = 0.0 if pred_dropout is None else float(pred_dropout)

        num_heads = 4 if hidden_features % 4 == 0 else (2 if hidden_features % 2 == 0 else 1)

        score_layers = min(num_layers, 4)

        if arch_mode == 'dual':
            self.score_branch = DirectedLineGATv2(
                node_in_dim=node_features,
                edge_in_dim=edge_features,
                hidden_dim=hidden_features,
                hidden_edge_scores=hidden_edge_scores,
                nr_classes=nr_classes,
                num_layers=score_layers,
                num_heads=num_heads,
                dropout=drop,
                pred_dropout=pred_drop,
            )

            self.cut_branch = GraphMambaCut(
                node_in_dim=node_features,
                edge_in_dim=edge_features,
                hidden_dim=hidden_features,
                hidden_edge_scores=hidden_edge_scores,
                nr_classes=nr_classes,
                rwse_steps=16,
                local_layers=3,
                mamba_layers=3,
                dropout=drop,
                pred_dropout=pred_drop,
            )

        elif arch_mode == 'linegat_only':
            self.backbone = DirectedLineGATv2(
                node_in_dim=node_features,
                edge_in_dim=edge_features,
                hidden_dim=hidden_features,
                hidden_edge_scores=hidden_edge_scores,
                nr_classes=nr_classes,
                num_layers=score_layers,
                num_heads=num_heads,
                dropout=drop,
                pred_dropout=pred_drop,
            )
            self.cut_head = nn.Sequential(
                nn.Linear(hidden_features, hidden_edge_scores),
                nn.LayerNorm(hidden_edge_scores),
                nn.GELU(),
                nn.Dropout(pred_drop),
                nn.Linear(hidden_edge_scores, nr_classes),
            )
            nn.init.xavier_uniform_(self.cut_head[-1].weight, gain=0.01)
            nn.init.constant_(self.cut_head[-1].bias, -math.log((1.0 - 0.02) / 0.02))

        elif arch_mode == 'mamba_only':
            self.backbone = GraphMambaCut(
                node_in_dim=node_features,
                edge_in_dim=edge_features,
                hidden_dim=hidden_features,
                hidden_edge_scores=hidden_edge_scores,
                nr_classes=nr_classes,
                rwse_steps=16,
                local_layers=3,
                mamba_layers=3,
                dropout=drop,
                pred_dropout=pred_drop,
            )
            self.score_head = nn.Sequential(
                nn.Linear(hidden_features * 4 + 1, hidden_edge_scores),
                nn.GELU(),
                nn.Dropout(pred_drop),
                nn.Linear(hidden_edge_scores, nr_classes),
            )
            nn.init.xavier_uniform_(self.score_head[-1].weight, gain=0.1)
            nn.init.constant_(self.score_head[-1].bias, -2.0)

    def forward(self, graph: dgl.DGLGraph, x: torch.Tensor, e_: torch.Tensor):
        src, dst = graph.edges()
        edge_index = torch.stack([src, dst], dim=0).long().to(x.device)

        if self.arch_mode == 'dual':
            gt_bin_scores = self.score_branch(x, edge_index, e_)
            malicious_scores = self.cut_branch(x, edge_index, e_)
        elif self.arch_mode == 'linegat_only':
            h = self.backbone.encode(x, edge_index, e_)
            gt_bin_scores = self.backbone.head(h)
            malicious_scores = self.cut_head(h)
        else:
            edge_repr = self.backbone.encode(x, edge_index, e_)
            gt_bin_scores = self.score_head(edge_repr)
            malicious_scores = self.backbone.head(edge_repr)

        return gt_bin_scores, malicious_scores


SymGatedGCNModel = GAMModel
