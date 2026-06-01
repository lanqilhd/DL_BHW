import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class StockMLP(nn.Module):
    """
    ResNet MLP + Dataset Embedding

    输入: (B, n_feat) 每个样本是一只股票在一个交易日的特征向量
    ds_ids: (B,)  dataset id (0~29)，用于嵌入
    输出: (B,)  预测的收益率
    """
    def __init__(self, n_feat_in, hidden=512, depth=4, dropout=0.25,
                 n_datasets=30, ds_embed_dim=32):
        super().__init__()
        self.ds_embed = nn.Embedding(n_datasets, ds_embed_dim)
        n_in = n_feat_in + ds_embed_dim
        self.bn_in = nn.BatchNorm1d(n_in)
        self.input_proj = nn.Sequential(
            nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(depth)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, ds_ids):
        emb = self.ds_embed(ds_ids)
        h = torch.cat([x, emb], dim=1)
        h = self.bn_in(h)
        h = self.input_proj(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)
