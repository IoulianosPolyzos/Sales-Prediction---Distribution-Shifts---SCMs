#!/usr/bin/env python3

import os
import warnings
import sys
from pathlib import Path

current_file = Path(__file__).resolve()

project_root = current_file.parents[2]

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import itertools
import yaml
import pandas as pd
import networkx as nx
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score,mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

import dowhy.gcm as gcm
from dowhy.gcm.fitting_sampling import fit_causal_model_of_target



sys.path.append(str(project_root))
from utils_scm import (
    get_all_descendants,
    setup_mechanisms,
    generate_synthetic_data,
    create_hybrid_dataset,
    run_whyshift_region_analysis, get_label_free_hybrid_weights, save_checkpoint, load_checkpoint
)

from scm_corporacion_favorita.scm_favorita_graph_utils import build_feature_graph

config_path = project_root / "scm_corporacion_favorita" / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

lgb_params = config["lgb_params"]

CONFIG = {
    'source_cities': ["Quito", "Guayaquil", "Cuenca", "Santo Domingo", "Machala", "Loja", "Manta"],
    'random_seed': 42,
}



# %%
print("PART 1: LOADING DATA & SETUP")

try:
    PARQUET_PATH = project_root / "corporacion_favorita_dataset" / "final_data_favorita.parquet"
    print(f">>> Loading Favorita Dataset from Parquet...")
    df = pd.read_parquet(PARQUET_PATH)

    # Drop redundant columns
    df = df.drop(
        columns=["date", "id", "item_nbr", "Season", "DayOfWeek", "Month", "WeekOfYear"],
        errors='ignore'
    )
    #df = df.fillna(0)

    print(f"Dataset shape: {df.shape}")
    print(f"Unique cities: {df['city'].nunique()}")

except Exception as e:
    print(f"ERROR: Failed to load dataset! {e}")
    raise

# %%
print("PART 2: DOMAIN SHIFT SPLIT (TRAIN/TEST BY CITIES)")

source_cities = CONFIG['source_cities']
target_cities = [c for c in df['city'].unique() if c not in source_cities]
CONFIG['target_cities'] = target_cities

# Split data based on city
source_df = df[df['city'].isin(source_cities)].copy().reset_index(drop=True)
target_df = df[df['city'].isin(target_cities)].copy().reset_index(drop=True)

# Subsample source data to ensure SCM computational feasibility
source_df = source_df.sample(n=min(1000000, len(source_df)), random_state=CONFIG['random_seed']).reset_index(drop=True)

# Split target domain into Adaptation Set (for refit) and Holdout Set (for evaluation)
adaptation_df, holdout_test_df = train_test_split(
    target_df,
    test_size=0.20,  # 80% adaptation
    random_state=CONFIG['random_seed']
)


adaptation_df = adaptation_df.sample(n=min(500000, len(adaptation_df)), random_state=CONFIG['random_seed']).reset_index(drop=True)
holdout_test_df = holdout_test_df.reset_index(drop=True)

print(f"Source cities: {source_cities}")
print(f"Source shape: {source_df.shape}")
print(f"\nTest cities: {target_cities}")
print(f"Adaptation set shape (for refit): {adaptation_df.shape}")
print(f"Holdout Test shape (for evaluation): {holdout_test_df.shape}")

# Verify exact domain separation
assert set(source_cities).isdisjoint(set(target_cities)), "Train/Test cities overlap!"
print("✓ Domain separation verified")

# %%
print("PART 3: PREPROCESSING")

try:
    categorical_cols_to_exclude = [
        "city", "state", "store_type", "family", "weather_condition",
        "store_nbr", "cluster", "class"
    ]

    for col in source_df.columns:
        if col not in categorical_cols_to_exclude:
            try:
                source_df[col] = pd.to_numeric(source_df[col], errors='raise')
                adaptation_df[col] = pd.to_numeric(adaptation_df[col], errors='raise')
                holdout_test_df[col] = pd.to_numeric(holdout_test_df[col], errors='raise')
                df[col] = pd.to_numeric(df[col], errors='raise')
            except ValueError:
                pass

    binary_nodes = [
        "IsHoliday", "is_near_holiday", "Is_Christmas_Season", "Is_Summer",
        "Is_Month_Start", "Is_Month_End", "onpromotion", "perishable", "earthquake_impact"
    ]
    for col in binary_nodes:
        source_df[col] = source_df[col].astype(int).astype(str)
        adaptation_df[col] = adaptation_df[col].astype(int).astype(str)
        holdout_test_df[col] = holdout_test_df[col].astype(int).astype(str)
        df[col] = df[col].astype(int).astype(str)

    categorical_nodes = ["city", "state", "store_type", "family", "weather_condition", "store_nbr", "cluster", "class"]
    for col in categorical_nodes:
        source_df[col] = source_df[col].astype(str)
        adaptation_df[col] = adaptation_df[col].astype(str)
        holdout_test_df[col] = holdout_test_df[col].astype(str)
        df[col] = df[col].astype(str)

    classifier_nodes = binary_nodes + categorical_nodes
    print(f"✓ Preprocessing complete (Classifier nodes: {len(classifier_nodes)})")

except Exception as e:
    print(f"ERROR: Preprocessing failed: {e}")
    raise
# %%
print("PART 4 & 5: CAUSAL GRAPH ANALYSIS & BUILDING")

# Build the base feature graph using the external utility
feature_graph, causal_groups, macro_graph = build_feature_graph(source_df.columns)

# Surgical Removal for City Shift: enforce mediated pathways
edges_to_remove = [
    ('city', 'unit_sales'),
    ('state', 'unit_sales')
]
for src, tgt in edges_to_remove:
    if feature_graph.has_edge(src, tgt):
        feature_graph.remove_edge(src, tgt)

# Identify causal descendants impacted by the intervention (City belongs to Location)
affected_groups = get_all_descendants(macro_graph, "Location")
affected_feature_nodes = []
for group in affected_groups:
    affected_feature_nodes.extend(causal_groups[group])

print(f"Direct children of Location: {set(macro_graph.successors('Location'))}")
print(f"Feature-level graph: {feature_graph.number_of_nodes()} nodes, {feature_graph.number_of_edges()} edges")
#
# # %%
# print("PART 6: FITTING STRUCTURAL CAUSAL MODEL ON TRAINING DATA")
#
# scm = gcm.StructuralCausalModel(feature_graph)
#
# try:
#     setup_mechanisms(scm, feature_graph, classifier_nodes, categorical_nodes, lgb_params)
#     print(f"Fitting SCM on training data (Source Cities)...")
#     gcm.fit(scm, source_df)
#     print("✓ Initial fit complete")
# except Exception as e:
#     print(f"ERROR: Failed to fit SCM: {e}")
#     raise
#
# # %%
# print("PART 7: SUPERVISED DOMAIN ADAPTATION")
#
# ordered_nodes = list(nx.topological_sort(feature_graph))
# nodes_to_refit = [
#     n for n in ordered_nodes
#     if n in affected_feature_nodes and n != "unit_sales"
# ]
#
# print(f"\nAdapting mechanisms to adaptation set ({len(nodes_to_refit)} nodes)...")
# try:
#     refit_count = 0
#     for node in nodes_to_refit:
#         try:
#             fit_causal_model_of_target(scm, node, adaptation_df)
#             refit_count += 1
#         except Exception as e:
#             print(f"Failed refit on {node}: {e}")
#     print(f"✓ Concept shift adaptation complete ({refit_count}/{len(nodes_to_refit)} nodes)")
# except Exception as e:
#     print(f"ERROR: Domain adaptation failed: {e}")
#     raise


CHECKPOINT_DIR = project_root / "checkpoints" / "favorita_city"
STAGE_NAME = "city_adapted"
USE_CHECKPOINT = False

scm_files = sorted(CHECKPOINT_DIR.glob(f"scm_{STAGE_NAME}_*.pkl"))
meta_files = sorted(CHECKPOINT_DIR.glob(f"metadata_{STAGE_NAME}_*.pkl"))

if USE_CHECKPOINT and scm_files and meta_files:
    print("PART 6 & 7: LOADING SCM FROM CHECKPOINT")
    scm, metadata = load_checkpoint(scm_files[-1], meta_files[-1])
else:
    print("PART 6: FITTING STRUCTURAL CAUSAL MODEL ON TRAINING DATA")
    scm = gcm.StructuralCausalModel(feature_graph)
    try:
        setup_mechanisms(scm, feature_graph, classifier_nodes, categorical_nodes, lgb_params)
        print("Fitting SCM on training data (Normal Days)...")
        # gcm.fit(scm, source_df)
        gcm.fit(scm, source_df.fillna(0))
        print("✓ Initial fit complete")
    except Exception as e:
        print(f"ERROR: Failed to fit SCM: {e}")
        raise

    print("PART 7: SUPERVISED DOMAIN ADAPTATION")
    ordered_nodes = list(nx.topological_sort(feature_graph))
    nodes_to_refit = [
        n for n in ordered_nodes
        if n in affected_feature_nodes and n != "unit_sales"
    ]

    print(f"\nAdapting mechanisms to adaptation set ({len(nodes_to_refit)} nodes)...")
    try:
        refit_count = 0
        for node in nodes_to_refit:
            try:
                fit_causal_model_of_target(scm, node, adaptation_df.fillna(0))
                #fit_causal_model_of_target(scm, node, adaptation_df)
                refit_count += 1
            except Exception as e:
                print(f"Failed refit on {node}: {e}")
        print(f"✓ Concept shift adaptation complete ({refit_count}/{len(nodes_to_refit)} nodes)")
    except Exception as e:
        print(f"ERROR: Domain adaptation failed: {e}")
        raise

    sales_parents = sorted(list(feature_graph.predecessors("unit_sales")))
    save_checkpoint(
        scm=scm,
        feature_graph=feature_graph,
        parents=sales_parents,
        metrics={},
        checkpoint_dir=CHECKPOINT_DIR,
        stage_name=STAGE_NAME
    )
#%%


# %%
print("PART 8 & 9: SYNTHETIC AND HYBRID DATA GENERATION")

num_synthetic_samples = min(50000, len(target_df))

sampled_target = adaptation_df.sample(n=num_synthetic_samples, replace=True, random_state=CONFIG['random_seed'])

aligned_city = sampled_target['city'].values
aligned_state = sampled_target['state'].values
aligned_store = sampled_target['store_nbr'].values
aligned_store_type = sampled_target['store_type'].values
aligned_cluster = sampled_target['cluster'].values

iter_city = itertools.cycle(aligned_city)
iter_state = itertools.cycle(aligned_state)
iter_store = itertools.cycle(aligned_store)
iter_store_type = itertools.cycle(aligned_store_type)
iter_cluster = itertools.cycle(aligned_cluster)

def int_city(x): return next(iter_city)
def int_state(x): return next(iter_state)
def int_store(x): return next(iter_store)
def int_store_type(x): return next(iter_store_type)
def int_cluster(x): return next(iter_cluster)

interventions_dict = {
    'state': int_state,
    'city': int_city,
    'store_nbr': int_store,
    'store_type': int_store_type,
    'cluster': int_cluster,
}


# 1. Synthetic Data Generation via Utility
clip_cols = ['unit_sales']
if 'transactions' in source_df.columns:
    clip_cols.append('transactions')

synthetic_dataset = generate_synthetic_data(
    scm=scm,
    interventions_dict=interventions_dict,
    num_samples=num_synthetic_samples,
    original_df=df,
    classifier_nodes=classifier_nodes,
    target_col='unit_sales',
    clip_cols=clip_cols
)
from dowhy.graph import get_ordered_predecessors

sales_parents = get_ordered_predecessors(scm.graph, 'unit_sales')
sales_mech = scm.causal_mechanism('unit_sales')
X_syn_parents = synthetic_dataset[sales_parents].to_numpy()
clean_sales = sales_mech.prediction_model.predict(X_syn_parents).flatten()
synthetic_dataset['unit_sales'] = np.clip(clean_sales, a_min=0, a_max=None)
print(f"Denoised Synthetic unit_sales Mean: {synthetic_dataset['unit_sales'].mean():.2f}")
print("\nTrain ML model on Synthetic Dataset...")

# Extrapolate functional mapping strictly via the synthetically generated Interventional distribution
X_syn = synthetic_dataset.drop(columns=['unit_sales'])
y_syn = synthetic_dataset['unit_sales']

ml_model_syn = LGBMRegressor(**lgb_params)
ml_model_syn.fit(X_syn, y_syn, categorical_feature=categorical_nodes)

print(f"\nTRAIN DATA STATS :")
print(f"  Mean: {source_df['unit_sales'].mean():.4f}")
print(f"  Std:  {source_df['unit_sales'].std():.4f}")

print(f"\nTESTDATA STATS :")
print(f"  Mean: {holdout_test_df['unit_sales'].mean():.4f}")
print(f"  Std:  {holdout_test_df['unit_sales'].std():.4f}")
# %%

print("\nEvaluation on Test Set ...")

# Format out-of-distribution Target set features for unbiased evaluation
X_test = holdout_test_df.drop(columns=['unit_sales'])
X_test = X_test[X_syn.columns]
for col in classifier_nodes:
    if col in X_test.columns:
        X_test[col] = pd.Categorical(X_test[col].astype(str), categories=X_syn[col].cat.categories)
y_test = holdout_test_df['unit_sales']

# Generate predictions utilizing the SCM-synthesized target model
y_pred = ml_model_syn.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print(f"Prediction Results on Test Set:")
print(f"  - Mean Absolute Error (MAE): {mae:.2f}")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}")
print(f"  - R²: {r2:.2f}")

results_df = pd.DataFrame({
    'City': holdout_test_df['city'].values,
    'Actual_Sales': y_test.values,
    'Predicted_Sales': y_pred
}).head(10)

print("\nFirst 10 predictions:")
print(results_df)
# %%


# 2. Hybrid Data Construction via Utility
hybrid_dataset = create_hybrid_dataset(
    source_df=source_df,
    synthetic_dataset=synthetic_dataset,
    original_df=df,
    classifier_nodes=classifier_nodes,
    target_col='unit_sales'
)



X_hybrid = hybrid_dataset.drop(columns=['unit_sales'])
y_hybrid = hybrid_dataset['unit_sales']

print("\nTraining ML Model on Hybrid Dataset...")
ml_model_hbr = LGBMRegressor(**lgb_params)

weights, wsyn, auc, preserved_ratio = get_label_free_hybrid_weights(
    source_df=source_df,
    adaptation_df=adaptation_df,
    synthetic_df=synthetic_dataset,
    feature_graph=feature_graph,
    target_col='unit_sales',
    categorical_nodes=categorical_nodes
)
print(f"Domain AUC: {auc:.4f} | Preserved Shift: {preserved_ratio:.3f} | wsyn: {wsyn:.5f}")

ml_model_hbr.fit(X_hybrid, y_hybrid, sample_weight=weights, categorical_feature=categorical_nodes)
print(f"\nTRAIN DATA STATS :")
print(f"  Mean: {source_df['unit_sales'].mean():.4f}")
print(f"  Std:  {source_df['unit_sales'].std():.4f}")

print(f"\nTESTDATA STATS :")
print(f"  Mean: {holdout_test_df['unit_sales'].mean():.4f}")
print(f"  Std:  {holdout_test_df['unit_sales'].std():.4f}")
print("\nEvaluation on Test Set ...")

X_test = holdout_test_df.drop(columns=['unit_sales'])
X_test = X_test[X_hybrid.columns]
for col in classifier_nodes:
    if col in X_test.columns:
        X_test[col] = pd.Categorical(X_test[col].astype(str), categories=X_hybrid[col].cat.categories)
y_test = holdout_test_df['unit_sales']

y_pred = ml_model_hbr.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)
print(f"\nPrediction Results:")
print(f"  - Mean Absolute Error (MAE): {mae:.2f}")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}")
print(f"  - R²: {r2:.2f}")

results_df = pd.DataFrame({
    'City': holdout_test_df['city'].values,
    'Actual_Sales': y_test.values,
    'Predicted_Sales': y_pred
}).head(10)

print("\nFirst 10 predictions:")
print(results_df)

X_base = source_df[X_hybrid.columns].copy()
for col in classifier_nodes:
    if col in X_base.columns:
        X_base[col] = pd.Categorical(X_base[col].astype(str), categories=X_hybrid[col].cat.categories)

base_model = LGBMRegressor(**lgb_params)
base_model.fit(X_base, source_df['unit_sales'], categorical_feature=categorical_nodes)
y_pred_base = base_model.predict(X_test)
print(f"Fair Baseline MAE: {mean_absolute_error(y_test, y_pred_base):.2f}")
# %%
print("PART 10: WHYSHIFT REGION ANALYSIS (DEGRADATION & RISK REGIONS)")


target_col = 'unit_sales'
n_whyshift = 100000
synth_sample = synthetic_dataset.sample(n=min(n_whyshift, len(synthetic_dataset)), random_state=CONFIG['random_seed'])
target_sample = holdout_test_df.sample(n=min(n_whyshift, len(holdout_test_df)), random_state=CONFIG['random_seed'])
source_sample = source_df.sample(n=min(n_whyshift, len(source_df)), random_state=CONFIG['random_seed'])
hybrid_sample = hybrid_dataset.sample(n=min(n_whyshift, len(hybrid_dataset)), random_state=CONFIG['random_seed'])


# 1. Target vs Synthetic
run_whyshift_region_analysis(
    df_source=synth_sample, df_target=target_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Synthetic", target_name="Target", plot_filename="FAV_TARGET_SYNTHETIC_CITY_REGION_test.png"
)

# 2. Source vs Synthetic
run_whyshift_region_analysis(
    df_source=source_sample, df_target=synth_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Source", target_name="Synthetic", plot_filename="FAV_SOURCE_SYNTHETIC_CITY_REGION_test.png"
)

# 3. Source vs Hybrid
run_whyshift_region_analysis(
    df_source=source_sample, df_target=hybrid_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Source", target_name="Hybrid", plot_filename="FAV_SOURCE_HYBRID_CITY_REGION_test.png"
)

# 4. Hybrid vs Target
run_whyshift_region_analysis(
    df_source=hybrid_sample, df_target=target_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Hybrid", target_name="Target", plot_filename="FAV_HYBRID_TARGET_CITY_REGION_test.png"
)