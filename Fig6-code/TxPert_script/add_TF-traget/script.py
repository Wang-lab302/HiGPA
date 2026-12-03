import argparse
import os
import sys

root_path = os.path.abspath(os.path.join(os.getcwd(), ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

import hydra
import scipy.sparse as sp
import torch
from lightning import Trainer
from omegaconf import OmegaConf
from torch.optim import AdamW
from tqdm.auto import tqdm

from gspp.data.datamodule import PertDataModule
from gspp.data.graphmodule import GSPGraph
from gspp.models.txpert import TxPert
from gspp.predictor import PertPredictor
from gspp.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate TxPert model.")
    parser.add_argument("--config_name", type=str, required=True, help="Hydra config file name.")
    parser.add_argument("--epochs", type=int, required=True, help="Maximum number of training epochs.")
    parser.add_argument("--patience", type=int, required=True, help="Early stopping patience.")
    parser.add_argument("--lr", type=float, required=True, help="Learning rate for AdamW.")
    parser.add_argument("--weight_decay", type=float, required=True, help="Weight decay for AdamW.")
    parser.add_argument("--save_path", type=str, required=True, help="File path to save the best model weights.")
    return parser.parse_args()


def forward_batch(model: TxPert, batch, device: str):
    """Run forward pass and compute loss for a single batch."""
    cntr = batch.control.to(device)
    p_emb = batch.p.to(device)
    target = batch.x[:, : model.adata_output_dim].to(device)
    cleaned_pert_idxs = [[p if p != "ctrl" else -1 for p in perts] for perts in batch.pert_idxs]

    prediction, intrinsic_mean, intrinsic_log_var = model(
        cntr=cntr,
        pert_idxs=cleaned_pert_idxs,
        p_emb=p_emb,
    )
    loss, logs = model.loss(
        prediction=prediction,
        intrinsic_mean=intrinsic_mean,
        intrinsic_log_var=intrinsic_log_var,
        target=target,
    )
    return loss, logs


def main(args: argparse.Namespace) -> None:
    with hydra.initialize(version_base="1.3", config_path="../configs"):
        cfg = hydra.compose(config_name=args.config_name, overrides=["mode=baseline"])

    gpu_available = torch.cuda.is_available()
    device = "cuda" if gpu_available else "cpu"
    set_seed(cfg.seed)

    # 1. Prepare DataModule
    data_args = OmegaConf.to_container(cfg.datamodule, resolve=True)
    datamodule = PertDataModule(**data_args)
    datamodule.prepare_data()

    # 2. Initialize Graph
    graph_args = OmegaConf.to_container(cfg.graph, resolve=True)
    print("Initializing GSPGraph...")
    graph = GSPGraph(
        pert2id=datamodule.pert2id,
        gene2id=datamodule.gene2id,
        **graph_args,
    )

    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # 3. Initialize Model & Optimizer
    model_args = OmegaConf.to_container(cfg.model, resolve=True)
    cntr_model_args = model_args.pop("cntr_model")
    pert_model_args = model_args.pop("pert_model")
    for key in ["model_type", "basal_mode", "slow_benchmark"]:
        model_args.pop(key, None)

    model = TxPert(
        input_dim=datamodule.input_dim,
        output_dim=datamodule.output_dim,
        adata_output_dim=datamodule.adata_output_dim,
        graph=graph,
        cntr_model_args=cntr_model_args,
        pert_model_args=pert_model_args,
        device=device,
        **model_args,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 4. Training & Validation Loop
    best_val_loss = float("inf")
    early_stop_counter = 0
    best_model_state = None

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0.0

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]")
        for batch in train_pbar:
            optimizer.zero_grad()
            loss, logs = forward_batch(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += loss.item()
            train_pbar.set_postfix(
                {
                    "Loss": f"{loss.item():.4f}",
                    "Recon": f"{logs['recon_loss'].item():.4f}",
                }
            )

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                v_loss, _ = forward_batch(model, batch, device)
                total_val_loss += v_loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch + 1:03d}: Train_L={avg_train_loss:.4f} | Val_L={avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            early_stop_counter += 1
            if early_stop_counter >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}.")
                break

    # 5. Save Best Checkpoint
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"Saved best model checkpoint to {args.save_path}")

    # 6. Final Evaluation on Test Set
    if sp.issparse(datamodule.adata.X):
        datamodule.adata.X = datamodule.adata.X.toarray()

    trainer = Trainer(accelerator="gpu" if gpu_available else "cpu")
    eval_model_args = OmegaConf.to_container(cfg.model, resolve=True)

    predictor = PertPredictor(
        input_dim=datamodule.input_dim,
        output_dim=datamodule.output_dim,
        adata_output_dim=datamodule.adata_output_dim,
        model_args=eval_model_args,
        graph=graph,
        device=device,
    ).to(device)

    if os.path.exists(args.save_path):
        state_dict = torch.load(args.save_path, map_location=device, weights_only=True)
        predictor.model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Checkpoint not found: {args.save_path}")

    trainer.test(predictor, datamodule)


if __name__ == "__main__":
    # Original parameters used in the paper:
    # --config_name config-exphormer-mdamb231_addGRN
    # --epochs 100
    # --patience 10
    # --lr 1e-3
    # --weight_decay 1e-5
    # --save_path txpert_best_exphormer_mdamb231_addGRN.pth
    #
    # Example command:
    # python script_2.py --config_name config-exphormer-mdamb231_addGRN --epochs 100 --patience 10 --lr 1e-3 --weight_decay 1e-5 --save_path txpert_best_exphormer_mdamb231_addGRN.pth
    args = parse_args()
    main(args)