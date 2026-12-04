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
import matplotlib.patches as mpatches

graph_dir = Path(CONFIG['checkpoint_dir'])

layers = {}
for node in nx.topological_sort(macro_graph):
    preds = list(macro_graph.predecessors(node))
    layers[node] = 0 if not preds else max(layers[p] for p in preds) + 1

max_layer = max(layers.values())
for node in macro_graph.nodes():
    if macro_graph.out_degree(node) == 0:
        layers[node] = max_layer

layer_nodes = {}
for node, l in layers.items():
    layer_nodes.setdefault(l, []).append(node)

pos_x_order = {node: i for l in layer_nodes for i, node in enumerate(layer_nodes[l])}
for _ in range(4):
    for l in range(1, max_layer + 1):
        layer_nodes[l].sort(
            key=lambda n: np.mean([pos_x_order[p] for p in macro_graph.predecessors(n)])
            if list(macro_graph.predecessors(n)) else pos_x_order[n]
        )
        for i, n in enumerate(layer_nodes[l]):
            pos_x_order[n] = i

pos = {}
x_spacing = 4.6
y_spacing = 3.2
for l, nodes_in_l in sorted(layer_nodes.items()):
    n = len(nodes_in_l)
    for i, node in enumerate(nodes_in_l):
        x = (i - (n - 1) / 2.0) * x_spacing
        y = -l * y_spacing
        pos[node] = (x, y)

fig, ax = plt.subplots(figsize=(18, 13), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

box_w, box_h = 2.5, 0.78

skip_left_idx = 0
skip_right_idx = 0

for u, v in macro_graph.edges():
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    layer_diff = layers[v] - layers[u]

    is_direct_to_target = (macro_graph.out_degree(v) == 0 and layer_diff > 1)
    edge_color = "#c53030" if is_direct_to_target else "#4a5568"
    edge_style = "--" if is_direct_to_target else "-"
    edge_alpha = 0.65 if is_direct_to_target else 0.88

    if layer_diff == 1:
        sx, sy = x1, y1 - box_h / 2.0
        tx, ty = x2, y2 + box_h / 2.0
        rad = 0.0
    else:
        if x1 <= 0:
            sx, sy = x1 - box_w / 2.0, y1
            tx, ty = x2 - box_w / 2.0, y2
            rad = 0.28 + 0.07 * skip_left_idx
            skip_left_idx += 1
        else:
            sx, sy = x1 + box_w / 2.0, y1
            tx, ty = x2 + box_w / 2.0, y2
            rad = -(0.28 + 0.07 * skip_right_idx)
            skip_right_idx += 1

    arrow = mpatches.FancyArrowPatch(
        (sx, sy),
        (tx, ty),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=8,head_width=4.5",
        color=edge_color,
        linestyle=edge_style,
        linewidth=1.6,
        alpha=edge_alpha,
        zorder=1
    )
    ax.add_patch(arrow)

# 4. Σχεδίαση κόμβων
for node, (x, y) in pos.items():
    if macro_graph.in_degree(node) == 0:
        facecolor, edgecolor = "#e6fffa", "#2c7a7b"
    elif macro_graph.out_degree(node) == 0:
        facecolor, edgecolor = "#fed7d7", "#c53030"
    else:
        facecolor, edgecolor = "#ebf8ff", "#2b6cb0"

    box = mpatches.FancyBboxPatch(
        (x - box_w / 2.0, y - box_h / 2.0),
        box_w,
        box_h,
        boxstyle="round,pad=0.06,rounding_size=0.15",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=2.2,
        zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x, y, node.replace("_", " "),
        ha="center", va="center",
        fontsize=11, fontweight="bold", color="#1a202c",
        zorder=4
    )

xs = [p[0] for p in pos.values()]
ys = [p[1] for p in pos.values()]
ax.set_xlim(min(xs) - box_w * 2.2, max(xs) + box_w * 2.2)
ax.set_ylim(min(ys) - box_h * 1.8, max(ys) + box_h * 1.8)
ax.axis("off")
plt.tight_layout()
plt.savefig(graph_dir / "macro_graph_walmart.png", dpi=220, bbox_inches="tight")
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