import numpy as np
import torch
import torch.nn as nn
import lightgbm as lgb
from pathlib import Path

N_DATASETS = 30
DS_EMBED_DIM = 32
N_FACTOR_COLS = 262
N_METRIC = 11
N_MFLOW = 5
N_REL = 2


def generate_signals(dataset_name: str, factors: np.ndarray) -> np.ndarray:
    """
    参数:
        dataset_name: "dataset0" ... "dataset29"
        factors: shape (T, 263), float32

    返回:
        signals: shape (T,), float32  预测的次日收益率
    """
    from model import StockMLP

    T = factors.shape[0]
    DS_ID_COL = 228
    N_COLS_FOR_EXTREME = 229

    X = np.where(np.isfinite(factors), factors, np.nan).astype(np.float32)

    ds_id = int(np.clip(X[0, DS_ID_COL], 0, N_DATASETS - 1))
    ds_ids = np.full(T, ds_id, dtype=np.int64)

    _default = Path("/workspace/submission")
    MODEL_DIR = _default if _default.exists() else Path(__file__).parent

    ext_path = MODEL_DIR / "model_extreme.txt"
    has_p_ext = ext_path.exists()
    if has_p_ext:
        ext_cls = lgb.Booster(model_file=str(ext_path))
        p_ext = ext_cls.predict(X[:, :N_COLS_FOR_EXTREME]).astype(np.float32)

    factor_cols = list(range(DS_ID_COL)) + list(range(DS_ID_COL + 1, X.shape[1]))
    X_nn = np.nan_to_num(X[:, factor_cols], nan=0.0, posinf=10.0, neginf=-10.0)

    if has_p_ext:
        X_nn = np.hstack([X_nn, p_ext.reshape(-1, 1)]).astype(np.float32)

    n_feat_in = X_nn.shape[1]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = MODEL_DIR / "rnn_gat2_best.pt"
    ckpt = torch.load(str(model_path), map_location=dev, weights_only=False)
    n_feat = ckpt.get("n_feat", n_feat_in)
    m = StockMLP(n_feat).to(dev)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()

    with torch.no_grad():
        xb = torch.from_numpy(X_nn).to(dev)
        db = torch.from_numpy(ds_ids).to(dev)
        preds = m(xb, db).cpu().float().numpy()

    return preds.astype(np.float32)
