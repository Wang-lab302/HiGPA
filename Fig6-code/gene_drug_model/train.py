import argparse
import copy
import gc
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def setup_logger(log_file: Optional[Path] = None) -> logging.Logger:
    """Configure unified console and file logging."""
    logger = logging.getLogger("LPM_Trainer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, mode="w")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def seed_everything(seed: int) -> None:
    """Fix all random seeds for full reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_reusable_datasets(
    data_paths: Dict[str, str],
    split_configs: Dict[str, List[float]],
    train_only_keys: List[str],
    logger: logging.Logger,
    random_seed: int = 42,
    filter_target_key: Optional[str] = "mda_gene",
    gene_col: str = "readout",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load datasets, perform group-wise splitting, and filter OOV entities."""
    raw_parts: Dict[str, List[pd.DataFrame]] = {"train": [], "val": [], "test": []}

    # 1. Extract gene coverage from non-target datasets for intersection filtering
    other_genes = set()
    if filter_target_key and filter_target_key in data_paths:
        logger.info(
            f"Extracting '{gene_col}' coverage from auxiliary datasets to filter '{filter_target_key}'..."
        )
        for key, path in data_paths.items():
            if key != filter_target_key:
                temp_genes = pd.read_parquet(path, columns=[gene_col])[gene_col].unique()
                other_genes.update(temp_genes)
        logger.info(f"Found {len(other_genes)} unique '{gene_col}' entities across auxiliary datasets.")

    # 2. Load data and split by perturbation groups
    for key, path in data_paths.items():
        logger.info(f"Loading '{key}' from {path}...")
        df = pd.read_parquet(path)
        df["task_id"] = 0 if "gene" in key else 1

        if key == filter_target_key and other_genes:
            before_rows, before_genes = len(df), df[gene_col].nunique()
            df = df[df[gene_col].isin(other_genes)].reset_index(drop=True)
            logger.info(
                f"  [Filter {key}] Unique {gene_col}: {before_genes} -> {df[gene_col].nunique()}, "
                f"Rows: {before_rows} -> {len(df)}"
            )

        if key in split_configs:
            r_train, r_val, r_test = split_configs[key]
            if not np.isclose(r_train + r_val + r_test, 1.0):
                raise ValueError(f"Split ratios for '{key}' must sum to 1.0, got {r_train + r_val + r_test}.")

            unique_perturbs = df["perturb"].unique()
            train_p, temp_p = train_test_split(
                unique_perturbs, train_size=r_train, random_state=random_seed
            )
            relative_test_size = r_test / (r_val + r_test)
            val_p, test_p = train_test_split(
                temp_p, test_size=relative_test_size, random_state=random_seed
            )

            raw_parts["train"].append(df[df["perturb"].isin(train_p)])
            raw_parts["val"].append(df[df["perturb"].isin(val_p)])
            raw_parts["test"].append(df[df["perturb"].isin(test_p)])

            logger.info(
                f"  [Group Split] {key}: Train/Val/Test Perturbs = {len(train_p)}/{len(val_p)}/{len(test_p)}"
            )
        elif key in train_only_keys:
            raw_parts["train"].append(df)
            logger.info(f"  [Full Train] {key}: {len(df)} rows")

        del df
        gc.collect()

    train_df = pd.concat(raw_parts["train"], axis=0, ignore_index=True)
    val_df = pd.concat(raw_parts["val"], axis=0, ignore_index=True)
    test_df = pd.concat(raw_parts["test"], axis=0, ignore_index=True)

    # 3. Filter Out-of-Vocabulary (OOV) IDs in validation and test sets
    def filter_oov(source_df: pd.DataFrame, reference_df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        cols = ["context", "perturb", "readout"]
        masks = [source_df[col].isin(set(reference_df[col].unique())) for col in cols]
        is_safe = np.logical_and.reduce(masks)
        filtered_count = int((~is_safe).sum())
        return source_df[is_safe].reset_index(drop=True), filtered_count

    val_df_safe, val_oov = filter_oov(val_df, train_df)
    test_df_safe, test_oov = filter_oov(test_df, train_df)
    if val_oov > 0:
        logger.warning(f"Filtered {val_oov} OOV rows from validation set.")
    if test_oov > 0:
        logger.warning(f"Filtered {test_oov} OOV rows from test set.")

    return train_df, val_df_safe, test_df_safe


def build_vocabs(train_df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    """Build entity-to-index lookup dictionaries from the training set."""
    def create_mapping(series: pd.Series) -> Dict[str, int]:
        return {str(val): idx for idx, val in enumerate(series.unique())}

    return (
        create_mapping(train_df["context"]),
        create_mapping(train_df["perturb"]),
        create_mapping(train_df["readout"]),
    )


def prepare_gpu_tensors(
    df: pd.DataFrame,
    vocabs: Tuple[Dict[str, int], Dict[str, int], Dict[str, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized mapping of DataFrame columns to GPU tensors."""
    vc, vp, vr = vocabs
    contexts = torch.tensor(df["context"].astype(str).map(vc).to_numpy(dtype=np.int64), device=device)
    perturbs = torch.tensor(df["perturb"].astype(str).map(vp).to_numpy(dtype=np.int64), device=device)
    readouts = torch.tensor(df["readout"].astype(str).map(vr).to_numpy(dtype=np.int64), device=device)
    values = torch.tensor(df["true_value"].to_numpy(dtype=np.float32), device=device)
    task_ids = torch.tensor(df["task_id"].to_numpy(dtype=np.int64), device=device)
    return contexts, perturbs, readouts, values, task_ids


class LPM(nn.Module):
    """Two-head Latent Perturbation Model (LPM) for genetic and chemical perturbations."""

    def __init__(
        self,
        num_c: int,
        num_p: int,
        num_r: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dropout_prob = dropout

        self.emb_c = nn.Embedding(num_c, embed_dim)
        # EmbeddingBag supports both single and combinatorial perturbations
        self.emb_p = nn.EmbeddingBag(num_p, embed_dim, mode="mean")
        self.emb_r = nn.Embedding(num_r, embed_dim)

        input_dim = 3 * embed_dim
        self.gene_head = self._build_mlp(input_dim, hidden_dim, num_layers)
        self.mol_head = self._build_mlp(input_dim, hidden_dim, num_layers)

        self.apply(self._init_weights)

    def _build_mlp(self, input_dim: int, hidden_dim: int, num_layers: int) -> nn.Sequential:
        layers: List[nn.Module] = []
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout_prob))
        layers.append(nn.Linear(hidden_dim if num_layers > 0 else input_dim, 1))
        return nn.Sequential(*layers)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding, nn.EmbeddingBag)):
            nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain("relu"))

    def forward(
        self,
        c: torch.Tensor,
        p: torch.Tensor,
        off: torch.Tensor,
        r: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([self.emb_c(c), self.emb_p(p, off), self.emb_r(r)], dim=1)
        preds = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

        gene_mask = task_ids == 0
        mol_mask = task_ids == 1

        if gene_mask.any():
            preds[gene_mask] = self.gene_head(x[gene_mask]).squeeze(-1)
        if mol_mask.any():
            preds[mol_mask] = self.mol_head(x[mol_mask]).squeeze(-1)

        return preds


@torch.no_grad()
def evaluate_in_memory(
    model: nn.Module,
    tensors: Tuple[torch.Tensor, ...],
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
) -> Tuple[float, np.ndarray]:
    """Run batched inference directly on GPU tensors to avoid CPU-GPU transfer bottlenecks."""
    model.eval()
    c_full, p_full, r_full, v_full, t_full = tensors
    n_samples = len(c_full)

    total_loss = 0.0
    all_preds: List[np.ndarray] = []

    for i in range(0, n_samples, batch_size):
        c_batch = c_full[i : i + batch_size]
        p_batch = p_full[i : i + batch_size]
        r_batch = r_full[i : i + batch_size]
        v_batch = v_full[i : i + batch_size]
        t_batch = t_full[i : i + batch_size]
        off_batch = torch.arange(len(c_batch), device=device)

        preds = model(c_batch, p_batch, off_batch, r_batch, t_batch)
        loss = criterion(preds, v_batch)

        total_loss += loss.item() * len(c_batch)
        all_preds.append(preds.cpu().numpy())

    return total_loss / n_samples, np.concatenate(all_preds)


def save_processed_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    vocabs: Tuple[Dict[str, int], Dict[str, int], Dict[str, int]],
    save_dir: Path,
    logger: logging.Logger,
) -> None:
    """Save indexed dataset splits and vocabulary mappings for reproducibility."""
    save_dir.mkdir(parents=True, exist_ok=True)
    vc, vp, vr = vocabs

    def map_df(df: pd.DataFrame) -> pd.DataFrame:
        mapped = pd.DataFrame({
            "context": df["context"].astype(str).map(vc).astype(np.int32),
            "perturb": df["perturb"].astype(str).map(vp).astype(np.int32),
            "readout": df["readout"].astype(str).map(vr).astype(np.int32),
            "task_id": df["task_id"].astype(np.int32),
            "true_value": df["true_value"].astype(np.float32),
        })
        return mapped

    map_df(train_df).to_parquet(save_dir / "train.parquet", index=False)
    map_df(val_df).to_parquet(save_dir / "val.parquet", index=False)
    map_df(test_df).to_parquet(save_dir / "test.parquet", index=False)

    with open(save_dir / "vocabs.json", "w", encoding="utf-8") as f:
        json.dump({"vc": vc, "vp": vp, "vr": vr}, f, indent=2)

    logger.info(f"Saved indexed datasets and vocabularies to {save_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Two-Head LPM for Perturbation Prediction")
    parser.add_argument("--config", type=str, default="configs.yaml", help="Path to YAML config file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output base directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed
    seed_everything(seed)

    base_dir = Path(args.output_dir or cfg["experiment"]["output_base_dir"])
    seed_dir = base_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(seed_dir / "train.log")
    logger.info(f"========== Running Experiment | Seed: {seed} ==========")

    # Save resolved config for exact run provenance
    with open(seed_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    data_cfg = cfg["data"]
    train_df, val_df, test_df = build_reusable_datasets(
        data_paths=data_cfg["paths"],
        split_configs=data_cfg["split_configs"],
        train_only_keys=data_cfg["train_only_keys"],
        logger=logger,
        random_seed=seed,
        filter_target_key=data_cfg.get("filter_target_key"),
        gene_col=data_cfg.get("gene_col", "readout"),
    )

    vocabs = build_vocabs(train_df)
    vc, vp, vr = vocabs

    if cfg["experiment"].get("save_processed_data", True):
        save_processed_data(train_df, val_df, test_df, vocabs, seed_dir / "split_data", logger)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading datasets onto {device} for in-memory training...")

    train_tensors = prepare_gpu_tensors(train_df, vocabs, device)
    val_tensors = prepare_gpu_tensors(val_df, vocabs, device)
    test_tensors = prepare_gpu_tensors(test_df, vocabs, device)

    model_cfg = cfg["model"]
    model = LPM(
        num_c=len(vc),
        num_p=len(vp),
        num_r=len(vr),
        embed_dim=model_cfg["embed_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)

    train_cfg = cfg["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    criterion = nn.MSELoss()

    batch_size = train_cfg["batch_size"]
    max_epochs = train_cfg["max_epochs"]
    patience = train_cfg["patience"]
    n_train = len(train_df)

    min_val_loss = float("inf")
    counter = 0
    best_state = None
    model_save_path = seed_dir / "best_model.pth"

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)

        pbar = tqdm(range(0, n_train, batch_size), desc=f"Epoch {epoch}/{max_epochs} [Train]", leave=False)
        for i in pbar:
            batch_idx = perm[i : i + batch_size]
            c = train_tensors[0][batch_idx]
            p = train_tensors[1][batch_idx]
            r = train_tensors[2][batch_idx]
            v = train_tensors[3][batch_idx]
            t = train_tensors[4][batch_idx]
            off = torch.arange(len(batch_idx), device=device)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(c, p, off, r, t), v)
            loss.backward()
            optimizer.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        val_loss, _ = evaluate_in_memory(model, val_tensors, criterion, device, batch_size=batch_size)

        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            counter = 0
            logger.info(f"Epoch {epoch:03d} | Val MSE improved to {val_loss:.4f} (checkpoint updated)")
        else:
            counter += 1
            logger.info(f"Epoch {epoch:03d} | Val MSE: {val_loss:.4f} | Patience: {counter}/{patience}")
            if counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}. Best Val MSE: {min_val_loss:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, model_save_path)
        logger.info(f"Saved best model weights (Val MSE: {min_val_loss:.4f}) to {model_save_path}")

    test_loss, test_preds = evaluate_in_memory(model, test_tensors, criterion, device, batch_size=batch_size)
    logger.info(f"[Seed {seed}] Final Test MSE: {test_loss:.4f}")

    test_df["predicted_value"] = test_preds
    test_pred_path = seed_dir / "test_predictions.parquet"
    test_df.to_parquet(test_pred_path, index=False)
    logger.info(f"[Seed {seed}] Test predictions saved to {test_pred_path}")


if __name__ == "__main__":
    main()