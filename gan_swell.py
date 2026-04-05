"""
Conditional WGAN-GP for SWELL-KW Multimodal Stress Dataset
============================================================
Generates synthetic minute-level samples conditioned on stress condition
(R=relaxation, N=neutral, I=interrupted, T=time-pressure).

Modalities merged:
  A - Computer interaction  : 16 features
  B - Facial expressions     : 40 features
  C - Body posture (Kinect)  : 92 features (avg + stdv of joint angles)
  D - Physiology             : 3 features (HR, RMSSD, SCL)

Usage:
  python gan_swell.py                   # train and generate
  python gan_swell.py --epochs 500      # custom epoch count
  python gan_swell.py --generate-only   # load checkpoint and generate
"""

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "0_SWELL" / "3 - Feature dataset" / "per sensor"
OUT_DIR  = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)

FILE_A  = DATA_DIR / "A - Computer interaction features (Ulog - All Features per minute)-Sheet_1.csv"
FILE_B  = DATA_DIR / "B - Facial expressions features (FaceReaderAllData_final (NaN is 999))-sheet_1.csv"
FILE_C  = DATA_DIR / "C - Body posture features (Kinect - final (annotated and selected))-sheet_1.csv"
FILE_D  = DATA_DIR / "D - Physiology features (HR_HRV_SCL - final).csv"

CHECKPOINT = OUT_DIR / "wgan_checkpoint.pt"
SYNTH_OUT  = OUT_DIR / "synthetic_swell_data.csv"
METRICS_OUT = OUT_DIR / "training_metrics.csv"

# ─── Config ──────────────────────────────────────────────────────────────────
CONDITION_MAP = {"R": 0, "N": 1, "I": 2, "T": 3}
NAN_SENTINEL  = 999          # dataset uses 999 for missing values
LATENT_DIM    = 128
N_CLASSES     = 4
BATCH_SIZE    = 128
LR            = 1e-4
BETAS         = (0.5, 0.999)
N_CRITIC      = 5            # critic updates per generator update
LAMBDA_GP     = 10           # gradient penalty weight
N_GENERATE    = 3000         # synthetic samples to produce after training


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_modality_A(path: Path) -> pd.DataFrame:
    """Computer interaction features (comma-separated)."""
    df = pd.read_csv(path)
    # Drop trailing unnamed columns
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    # Keep only rows with valid condition
    df = df[df["Condition"].isin(CONDITION_MAP)]
    feat_cols = [c for c in df.columns if c not in ("PP", "Blok", "Condition", "timestamp")]
    df[feat_cols] = df[feat_cols].replace(NAN_SENTINEL, np.nan)
    df["PP"] = df["PP"].str.strip()
    df["timestamp"] = df["timestamp"].astype(str).str.strip()
    return df[["PP", "Condition", "timestamp"] + feat_cols].add_suffix("_A").rename(
        columns={"PP_A": "PP", "Condition_A": "Condition", "timestamp_A": "timestamp"}
    )


def load_modality_B(path: Path) -> pd.DataFrame:
    """Facial expression features (semicolon-separated)."""
    df = pd.read_csv(path, sep=";")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df[df["Condition"].isin(CONDITION_MAP)]
    feat_cols = [c for c in df.columns if c not in ("PP", "Blok", "Condition", "timestamp")]
    df[feat_cols] = df[feat_cols].replace(NAN_SENTINEL, np.nan)
    df["PP"] = df["PP"].astype(str).str.strip()
    df["timestamp"] = df["timestamp"].astype(str).str.strip()
    return df[["PP", "Condition", "timestamp"] + feat_cols].add_suffix("_B").rename(
        columns={"PP_B": "PP", "Condition_B": "Condition", "timestamp_B": "timestamp"}
    )


def load_modality_C(path: Path, condition_lookup: pd.DataFrame) -> pd.DataFrame:
    """Kinect body posture features.

    The Kinect CSV has no Condition string — only a block number in column 'C'.
    We obtain Condition by joining on PP + timestamp with a lookup built from file A.
    Duplicate-header rows (where C == 'C') are dropped automatically.
    """
    df = pd.read_csv(path, dtype=str)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    # Drop spurious duplicate-header rows
    df = df[df["C"] != "C"].copy()
    df["PP"] = df["PP"].str.strip()
    df["timestamp"] = df["timestamp"].str.strip()

    # Attach Condition from the lookup (PP + timestamp → Condition)
    df = df.merge(condition_lookup, on=["PP", "timestamp"], how="inner")
    df = df[df["Condition"].isin(CONDITION_MAP)]

    feat_cols = [c for c in df.columns if c not in ("PP", "C", "Blok", "Condition", "timestamp")]
    for col in feat_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(NAN_SENTINEL, np.nan)

    return df[["PP", "Condition", "timestamp"] + feat_cols].add_suffix("_C").rename(
        columns={"PP_C": "PP", "Condition_C": "Condition", "timestamp_C": "timestamp"}
    )


def load_modality_D(path: Path) -> pd.DataFrame:
    """Physiology features HR / RMSSD / SCL (comma-separated).

    The spreadsheet has trailing note columns (e.g. '999 is NaN') — drop all Unnamed cols.
    """
    df = pd.read_csv(path)
    # Drop ALL unnamed/note columns (includes the '999 is NaN' annotation cell)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if "Condition" in df.columns:
        df = df[df["Condition"].isin(CONDITION_MAP)]
    feat_cols = [c for c in df.columns if c not in ("PP", "C", "Blok", "Condition", "timestamp")]
    for col in feat_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(NAN_SENTINEL, np.nan)
    df["PP"] = df["PP"].astype(str).str.strip()
    df["timestamp"] = df["timestamp"].astype(str).str.strip()
    return df[["PP", "Condition", "timestamp"] + feat_cols].add_suffix("_D").rename(
        columns={"PP_D": "PP", "Condition_D": "Condition", "timestamp_D": "timestamp"}
    )


def load_and_merge() -> tuple[np.ndarray, np.ndarray, list[str], MinMaxScaler]:
    """Load all modalities, merge on PP+Condition+timestamp, return arrays."""
    print("Loading modality A (Computer interaction)...")
    dfA = load_modality_A(FILE_A)
    print(f"  → {len(dfA)} rows, {dfA.shape[1]-3} features")

    # Build PP+timestamp → Condition lookup from file A (most complete)
    raw_A = pd.read_csv(FILE_A)
    raw_A = raw_A.loc[:, ~raw_A.columns.str.startswith("Unnamed")]
    raw_A = raw_A[raw_A["Condition"].isin(CONDITION_MAP)]
    condition_lookup = (raw_A[["PP", "timestamp", "Condition"]]
                        .assign(PP=lambda d: d["PP"].str.strip(),
                                timestamp=lambda d: d["timestamp"].astype(str).str.strip())
                        .drop_duplicates(subset=["PP", "timestamp"])
                        .reset_index(drop=True))

    print("Loading modality B (Facial expressions)...")
    dfB = load_modality_B(FILE_B)
    print(f"  → {len(dfB)} rows, {dfB.shape[1]-3} features")

    print("Loading modality C (Body posture)...")
    dfC = load_modality_C(FILE_C, condition_lookup)
    print(f"  → {len(dfC)} rows, {dfC.shape[1]-3} features")

    print("Loading modality D (Physiology)...")
    dfD = load_modality_D(FILE_D)
    print(f"  → {len(dfD)} rows, {dfD.shape[1]-3} features")

    # Merge — outer to keep as many samples as possible, then drop all-NaN rows
    print("Merging modalities...")
    merge_keys = ["PP", "Condition", "timestamp"]
    df = (dfA
          .merge(dfB, on=merge_keys, how="outer")
          .merge(dfC, on=merge_keys, how="outer")
          .merge(dfD, on=merge_keys, how="outer"))

    print(f"  → merged shape: {df.shape}")

    # Encode labels
    df["label"] = df["Condition"].map(CONDITION_MAP)
    df = df.dropna(subset=["label"])

    feat_cols = [c for c in df.columns if c not in merge_keys + ["label"]]
    # Force all feature columns to numeric (drops any stray string annotations)
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # Impute remaining NaNs with column median
    col_medians = np.nanmedian(X, axis=0)
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])

    # Drop columns that are still all-NaN after imputation
    valid_cols = ~np.all(np.isnan(X), axis=0)
    X = X[:, valid_cols]
    feat_cols = [f for f, v in zip(feat_cols, valid_cols) if v]

    # Clip extreme outliers (beyond 1st/99th percentile) before scaling so
    # MinMaxScaler isn't dominated by a handful of extreme values.
    p1  = np.nanpercentile(X, 1,  axis=0)
    p99 = np.nanpercentile(X, 99, axis=0)
    X   = np.clip(X, p1, p99)

    # Scale to [-1, 1] — required for Tanh output on the generator
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X = scaler.fit_transform(X)

    print(f"Final dataset: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"Class distribution: { {k: int((y==v).sum()) for k,v in CONDITION_MAP.items()} }")
    return X.astype(np.float32), y, feat_cols, scaler


# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def _block(in_dim: int, out_dim: int, normalize: bool = True) -> list:
    layers = [nn.Linear(in_dim, out_dim)]
    if normalize:
        layers.append(nn.BatchNorm1d(out_dim, momentum=0.1))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class Generator(nn.Module):
    def __init__(self, latent_dim: int, n_classes: int, out_dim: int):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)
        in_dim = latent_dim + n_classes
        self.net = nn.Sequential(
            *_block(in_dim,    256, normalize=False),
            *_block(256,       512),
            *_block(512,      1024),
            nn.Linear(1024, out_dim),
            nn.Tanh(),   # bound output to [-1, 1] matching MinMaxScaler range
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.label_emb(labels)
        x = torch.cat([z, cond], dim=1)
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.net = nn.Sequential(
            nn.Linear(in_dim + n_classes, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.label_emb(labels)
        inp = torch.cat([x, cond], dim=1)
        return self.net(inp)


# ─────────────────────────────────────────────────────────────────────────────
# 3. GRADIENT PENALTY
# ─────────────────────────────────────────────────────────────────────────────

def gradient_penalty(
    critic: Critic,
    real: torch.Tensor,
    fake: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    batch = real.size(0)
    alpha = torch.rand(batch, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interp = critic(interpolated, labels)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return gp


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 300,
    device: torch.device = torch.device("cpu"),
) -> tuple[Generator, list[dict]]:
    feat_dim = X.shape[1]

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    G = Generator(LATENT_DIM, N_CLASSES, feat_dim).to(device)
    C = Critic(feat_dim, N_CLASSES).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=BETAS)
    opt_C = torch.optim.Adam(C.parameters(), lr=LR, betas=BETAS)

    history = []

    for epoch in range(1, epochs + 1):
        g_losses, c_losses, gp_values = [], [], []

        for real_x, real_y in loader:
            real_x, real_y = real_x.to(device), real_y.to(device)
            batch = real_x.size(0)

            # ── Critic update ─────────────────────────────────────
            for _ in range(N_CRITIC):
                z = torch.randn(batch, LATENT_DIM, device=device)
                fake_x = G(z, real_y).detach()

                c_real = C(real_x, real_y).mean()
                c_fake = C(fake_x, real_y).mean()
                gp     = gradient_penalty(C, real_x, fake_x, real_y, device)
                loss_C = c_fake - c_real + LAMBDA_GP * gp

                opt_C.zero_grad()
                loss_C.backward()
                opt_C.step()

            c_losses.append(loss_C.item())
            gp_values.append(gp.item())

            # ── Generator update ──────────────────────────────────
            z = torch.randn(batch, LATENT_DIM, device=device)
            fake_x  = G(z, real_y)
            loss_G  = -C(fake_x, real_y).mean()

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            g_losses.append(loss_G.item())

        mean_c = float(np.mean(c_losses))
        mean_g = float(np.mean(g_losses))
        mean_gp = float(np.mean(gp_values))
        history.append({"epoch": epoch, "loss_C": mean_c, "loss_G": mean_g, "gp": mean_gp})

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}/{epochs}  "
                  f"loss_C={mean_c:+.4f}  loss_G={mean_g:+.4f}  GP={mean_gp:.4f}")

    return G, history


# ─────────────────────────────────────────────────────────────────────────────
# 5. SYNTHESIS & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_samples(
    G: Generator,
    n: int,
    scaler: MinMaxScaler,
    feat_cols: list[str],
    device: torch.device,
) -> pd.DataFrame:
    """Generate n samples balanced across conditions, inverse-transform to original scale."""
    G.eval()
    n_per_class = n // N_CLASSES
    frames = []
    cond_inv = {v: k for k, v in CONDITION_MAP.items()}

    with torch.no_grad():
        for cls_idx in range(N_CLASSES):
            z = torch.randn(n_per_class, LATENT_DIM, device=device)
            labels = torch.full((n_per_class,), cls_idx, dtype=torch.long, device=device)
            fake = G(z, labels).cpu().numpy()
            fake_orig = scaler.inverse_transform(fake)
            df_cls = pd.DataFrame(fake_orig, columns=feat_cols)
            df_cls.insert(0, "Condition", cond_inv[cls_idx])
            df_cls.insert(0, "source", "synthetic")
            frames.append(df_cls)

    return pd.concat(frames, ignore_index=True)


def evaluate(real_X: np.ndarray, synth_df: pd.DataFrame,
             feat_cols: list[str], scaler: MinMaxScaler) -> None:
    """Compare real and synthetic data in the same [-1,1] scaled space."""
    feat_orig = synth_df[feat_cols].values.astype(np.float32)
    # Inverse-transform real to original scale, then re-scale synthetic the same way
    # Simpler: just compare both in the [-1,1] scaled space that the GAN was trained on.
    # We clamp synthetic to [-1,1] before comparing (Tanh guarantees this anyway).
    synth_scaled = np.clip(
        scaler.transform(np.clip(feat_orig,
                                 scaler.data_min_, scaler.data_max_)),
        -1, 1
    ).astype(np.float32)

    print("\n─── Statistical Similarity (both in [-1,1] scaled space) ───")
    print(f"{'Metric':<12}  {'Real':>10}  {'Synthetic':>10}")
    print(f"{'Mean':<12}  {real_X.mean():>10.4f}  {synth_scaled.mean():>10.4f}")
    print(f"{'Std':<12}  {real_X.std():>10.4f}  {synth_scaled.std():>10.4f}")
    print(f"{'Min':<12}  {real_X.min():>10.4f}  {synth_scaled.min():>10.4f}")
    print(f"{'Max':<12}  {real_X.max():>10.4f}  {synth_scaled.max():>10.4f}")

    mae_per_feat = np.abs(real_X.mean(0) - synth_scaled.mean(0)).mean()
    print(f"\nMean absolute error on per-feature means: {mae_per_feat:.4f}")
    print("  (closer to 0 = better feature-level fidelity)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Conditional WGAN-GP for SWELL-KW dataset")
    parser.add_argument("--epochs",        type=int,  default=300,   help="Training epochs")
    parser.add_argument("--generate-only", action="store_true",      help="Skip training, load checkpoint")
    parser.add_argument("--n-generate",    type=int,  default=N_GENERATE, help="Synthetic samples to generate")
    parser.add_argument("--device",        type=str,  default="auto", help="cpu | cuda | auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # ── Load data ────────────────────────────────────────────────────────────
    X, y, feat_cols, scaler = load_and_merge()
    feat_dim = X.shape[1]

    # ── Train or load ────────────────────────────────────────────────────────
    G = Generator(LATENT_DIM, N_CLASSES, feat_dim).to(device)

    if args.generate_only and CHECKPOINT.exists():
        print(f"\nLoading checkpoint from {CHECKPOINT}")
        ckpt = torch.load(CHECKPOINT, map_location=device)
        G.load_state_dict(ckpt["generator"])
        history = []
    else:
        print(f"\nTraining WGAN-GP for {args.epochs} epochs...")
        G, history = train(X, y, epochs=args.epochs, device=device)

        # Save checkpoint
        torch.save({"generator": G.state_dict(),
                    "feat_cols": feat_cols,
                    "scaler_min": scaler.min_,
                    "scaler_scale": scaler.scale_}, CHECKPOINT)
        print(f"Checkpoint saved → {CHECKPOINT}")

        # Save training metrics
        if history:
            pd.DataFrame(history).to_csv(METRICS_OUT, index=False)
            print(f"Training metrics  → {METRICS_OUT}")

    # ── Generate ─────────────────────────────────────────────────────────────
    print(f"\nGenerating {args.n_generate} synthetic samples...")
    synth_df = generate_samples(G, args.n_generate, scaler, feat_cols, device)
    synth_df.to_csv(SYNTH_OUT, index=False)
    print(f"Synthetic data    → {SYNTH_OUT}  ({len(synth_df)} rows × {synth_df.shape[1]} cols)")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    evaluate(X, synth_df, feat_cols, scaler)

    print("\nDone.")


if __name__ == "__main__":
    main()
