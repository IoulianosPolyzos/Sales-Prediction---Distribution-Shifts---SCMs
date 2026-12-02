#!/usr/bin/env python3

import os
import warnings
import sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- Setup project paths ---
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import yaml
import pandas as pd
import networkx as nx
from sklearn.model_selection import train_test_split
from scm_walmart.custom_mape import *

import dowhy.gcm as gcm

# Ignore warnings for cleaner output
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parents[1]))

from utils_scm import (
    save_checkpoint,
    load_checkpoint,
    setup_mechanisms,
    evaluate_sales_on_holdout
)

sys.path.append(str(current_dir.parent))
from scm_walmart.scm_walmart_graph_utils import build_feature_graph

# --- Load configurations ---
config_path = project_root / "scm_walmart" / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

lgb_params = config["lgb_params"]

CONFIG = {
    'random_seed': 42,
    'test_sample_size': 50000,
    'checkpoint_dir': './checkpoints_baseline_walmart',
}

# Create checkpoint directory if it does not exist
Path(CONFIG['checkpoint_dir']).mkdir(exist_ok=True, parents=True)

# %%
print("PART 1: LOADING DATA & SETUP")

try:
    CSV_PATH = project_root / "walmart_dataset" / "final_data_walmart.csv"
    df = pd.read_csv(CSV_PATH)

    # Drop unnecessary columns
    df = df.drop(
        columns=["Date", "Season", "DayOfWeek", "Month", "WeekOfYear"],
        errors='ignore'
    )
    df = df.fillna(0)

    print(f"Dataset shape: {df.shape}")

except FileNotFoundError:
    print("ERROR: Data file 'final_data_walmart.csv' not found!")
    raise

# %%
print("PART 2: RANDOM SPLIT 70/30")

# Perform a random split of the data into 70% training and 30% testing
train_df, test_df = train_test_split(
    df,
    test_size=0.30,
    random_state=CONFIG['random_seed']
)

# Reset indices for both dataframes
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# %%
print("PART 3: PREPROCESSING")

try:
    # Define categorical columns to exclude from numeric conversion
    categorical_cols_to_exclude = [
        "city", "Type", "weather_condition",
        "Store", "Dept"
    ]

    # Convert remaining columns to numeric
    for col in train_df.columns:
        if col not in categorical_cols_to_exclude:
            try:
                train_df[col] = pd.to_numeric(train_df[col], errors='raise')
                test_df[col] = pd.to_numeric(test_df[col], errors='raise')
            except ValueError as e:
                print(f"WARNING: Could not convert {col} to numeric: {e}")

    # Binary encoding: Convert binary columns to string categorical representation
    binary_nodes = ["IsHoliday", "is_near_holiday", "Is_Christmas_Season", "Is_Summer", "Is_Month_Start",
                    "Is_Month_End"]
    for col in binary_nodes:
        if col in train_df.columns:
            train_df[col] = train_df[col].astype(int).astype(str)
            test_df[col] = test_df[col].astype(int).astype(str)

    # Categorical encoding: Ensure text/categorical nodes are of type string
    categorical_nodes = ["Type", "weather_condition", "Store", "Dept", "city"]
    for col in categorical_nodes:
        if col in train_df.columns:
            train_df[col] = train_df[col].astype(str)
            test_df[col] = test_df[col].astype(str)

    classifier_nodes = binary_nodes + categorical_nodes
    print(f"Preprocessing complete (Classifier nodes: {len(classifier_nodes)})")

except Exception as e:
    print(f"ERROR: Preprocessing failed: {e}")
    raise

# %%
print("PART 4 & 5: CAUSAL GRAPH ANALYSIS & BUILDING")

# Build the feature-level directed acyclic graph (DAG)
feature_graph, causal_groups, macro_graph = build_feature_graph(train_df.columns)

print(f"Feature-level graph: {feature_graph.number_of_nodes()} nodes, {feature_graph.number_of_edges()} edges")
import math
import matplotlib.patches as mpatches


def _dist_point_to_segment(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    ab_len2 = abx * abx + aby * aby
    if ab_len2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab_len2))
    proj_x, proj_y = ax + t * abx, ay + t * aby
    return math.hypot(px - proj_x, py - proj_y)


def _side_of_line(px, py, ax, ay, bx, by):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


graph_dir = Path(CONFIG['checkpoint_dir'])
fig, ax = plt.subplots(figsize=(17, 12), dpi=180)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

pos = nx.shell_layout(macro_graph, scale=3.2)

node_radius_data = 0.34
node_size = 5200

nodes_artist = nx.draw_networkx_nodes(
    macro_graph,
    pos,
    ax=ax,
    node_size=node_size,
    node_color="#cfe8f5",
    edgecolors="#2b6cb0",
    linewidths=2.0,
)
if nodes_artist is not None:
    nodes_artist.set_zorder(3)

nx.draw_networkx_labels(
    macro_graph,
    pos,
    ax=ax,
    font_size=10.5,
    font_weight="bold",
    font_color="#1a202c",
    zorder=4
)

for idx, (u, v) in enumerate(macro_graph.edges()):
    x1, y1 = pos[u]
    x2, y2 = pos[v]

    rad = 0.14 if idx % 2 == 0 else -0.14

    for w, (wx, wy) in pos.items():
        if w in (u, v):
            continue
        dist = _dist_point_to_segment(wx, wy, x1, y1, x2, y2)
        if dist < node_radius_data * 1.45:
            side = _side_of_line(wx, wy, x1, y1, x2, y2)
            rad = -0.32 if side >= 0 else 0.32
            break

    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length > 0:
        ux, uy = dx / length, dy / length
        sx, sy = x1 + ux * node_radius_data, y1 + uy * node_radius_data
        tx, ty = x2 - ux * node_radius_data, y2 - uy * node_radius_data
    else:
        sx, sy, tx, ty = x1, y1, x2, y2

    arrow = mpatches.FancyArrowPatch(
        (sx, sy),
        (tx, ty),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=8,head_width=5",
        color="#4a5568",
        linewidth=1.6,
        alpha=0.9,
        zorder=2
    )
    ax.add_patch(arrow)

ax.set_aspect("equal")
ax.margins(0.15)
ax.axis("off")
plt.tight_layout()
plt.savefig(graph_dir / "macro_graph_walmart.png", dpi=180, bbox_inches="tight")
plt.close(fig)
# %%
print("PART 6: FITTING STRUCTURAL CAUSAL MODEL ON TRAINING DATA")

# Initialize the Structural Causal Model with the built graph
scm = gcm.StructuralCausalModel(feature_graph)

try:
    # Assign mechanisms (e.g., Regressors and Classifiers) to the graph nodes
    setup_mechanisms(scm, feature_graph, classifier_nodes, categorical_nodes, lgb_params)
    print("Fitting SCM on training data...")
    gcm.fit(scm, train_df)
except Exception as e:
    print(f"ERROR: Failed to fit SCM: {e}")
    raise

# %%
print("PART 7: EVALUATION ON TEST SET (BASELINE SCM)")

try:
    # Sample from the test set for evaluation
    test_sample_size = min(CONFIG.get('test_sample_size', 50000), len(test_df))
    test_sample = test_df.sample(n=test_sample_size, random_state=CONFIG['random_seed']).reset_index(drop=True)

    # Evaluate predictive performance on target column
    baseline_metrics = evaluate_sales_on_holdout(
        scm, feature_graph, test_sample, "BASELINE SCM", target_col="Weekly_Sales"
    )

    print("\nBASELINE SCM PREDICTION METRICS")
    print(f"MAE:  {baseline_metrics['MAE']:.4f}")
    print(f"RMSE: {baseline_metrics['RMSE']:.4f}")
    print(f"MAPE: {baseline_metrics['MAPE']:.4f}")
    print(f"R²:   {baseline_metrics['R2']:.4f}")

except Exception as e:
    print(f"ERROR: Baseline evaluation failed: {e}")
    raise

# %%

# %%
import gc
from functools import partial
from dowhy.gcm.model_evaluation import EvaluateCausalModelConfig

# %%
print("PART 8: CAUSAL GRAPH EVALUATION (FALSIFICATION)")

try:
    if 'test_sample' in locals():
        del test_sample
    gc.collect()

    eval_sample_size = min(600, len(test_df))
    eval_df = test_df.sample(n=eval_sample_size, random_state=CONFIG['random_seed']).reset_index(drop=True)

    eval_config = EvaluateCausalModelConfig(
        max_num_permutations_falsify=10,
        n_jobs=4,
        independence_test_falsify=partial(gcm.kernel_based, use_bootstrap=False, max_num_samples_run=250),
        conditional_independence_test_falsify=partial(gcm.kernel_based, use_bootstrap=False, max_num_samples_run=250),
    )

    print(f"Running causal model evaluation on {len(eval_df)} samples with 4 jobs...")
    evaluation_metrics = gcm.evaluate_causal_model(
        scm,
        eval_df,
        evaluate_causal_mechanisms=True,
        evaluate_invertibility_assumptions=False,
        evaluate_overall_kl_divergence=False,
        evaluate_causal_structure=True,
        config=eval_config
    )

    evaluation_metrics.plot_falsification_histogram = False
    print(evaluation_metrics)

    plot_path = Path(CONFIG['checkpoint_dir']) / "graph_falsification_walmart.png"
    gcm.falsify.plot_evaluation_results(evaluation_metrics.graph_falsification)
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Graph falsification plot saved to '{plot_path}'")

except Exception as e:
    print(f"ERROR: Causal evaluation/plotting failed: {e}")