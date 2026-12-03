#!/usr/bin/env python3

import os
import warnings
import sys
import re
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor

import dowhy.gcm as gcm
from dowhy.gcm.fitting_sampling import fit_causal_model_of_target

sys.path.append(str(project_root))
from utils_scm import (
    get_all_descendants,
    setup_mechanisms,
    generate_synthetic_data,
    create_hybrid_dataset,
    run_whyshift_region_analysis,
    extract_high_shift_rules, get_label_aware_hybrid_weights
)
from whyshift.region_analysis import shared_reweight

from scm_corporacion_favorita.scm_favorita_graph_utils import build_feature_graph

config_path = project_root / "scm_corporacion_favorita" / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

lgb_params = config["lgb_params"]

CONFIG = {
    'source_domain': 'Normal Days (Is_Christmas_Season=0)',
    'target_domain': 'Christmas Days (Is_Christmas_Season=1)',
    'random_seed': 42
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
    print(f"Is_Christmas_Season distribution:")
    print(f"  Normal Days (0): {(df['Is_Christmas_Season'] == 0).sum()} records")
    print(f"  Christmas Days (1): {(df['Is_Christmas_Season'] == 1).sum()} records")

except Exception as e:
    print(f"ERROR: Failed to load dataset! {e}")
    raise

# %%
print("\nPART 2: DOMAIN SHIFT SPLIT (MIXED TRAIN/TEST SETTINGS)")

df['Is_Christmas_Season'] = df['Is_Christmas_Season'].astype(int)

# Extract domains based on Christmas Season
source_df = df[df['Is_Christmas_Season'] == 0].copy().reset_index(drop=True)
target_df = df[df['Is_Christmas_Season'] == 1].copy().reset_index(drop=True)

# 1. Subsample to ensure SCM computational feasibility
source_df = source_df.sample(n=min(1000000, len(source_df)), random_state=CONFIG['random_seed']).reset_index(drop=True)
target_df = target_df.sample(n=min(1000000, len(target_df)), random_state=CONFIG['random_seed']).reset_index(drop=True)

# 2. Split each domain to construct the pooled dataset
# Source: 90% goes to train, 10% goes to test
source_domain_train, source_domain_test = train_test_split(
    source_df, test_size=0.1, random_state=CONFIG['random_seed']
)

source_domain_train = source_domain_train.reset_index(drop=True)
source_domain_test = source_domain_test.reset_index(drop=True)

# Target: 10% goes to train, 90% goes to test
target_domain_train, target_domain_test = train_test_split(
    target_df, test_size=0.9, random_state=CONFIG['random_seed']
)

target_domain_train = target_domain_train.reset_index(drop=True)
target_domain_test = target_domain_test.reset_index(drop=True)

# 3. Create Pooled (Mixed) Train and Test sets
train_df = pd.concat([source_domain_train, target_domain_train], axis=0).sample(frac=1, random_state=CONFIG[
    'random_seed']).reset_index(drop=True)
test_df = pd.concat([source_domain_test, target_domain_test], axis=0).sample(frac=1, random_state=CONFIG[
    'random_seed']).reset_index(drop=True)

print(f"\nDtrain (90% Normal Days + 10% Christmas Days) shape: {train_df.shape}")
print(f"  - Source instances: {len(source_domain_train)}")
print(f"  - Target instances: {len(target_domain_train)}")

print(f"\nDtest (10% Normal Days + 90% Christmas Days) shape: {test_df.shape}")
print(f"  - Source instances: {len(source_domain_test)}")
print(f"  - Target instances: {len(target_domain_test)}")

# %%
print("\nPART 3: PREPROCESSING")

try:
    categorical_cols_to_exclude = [
        "city", "state", "store_type", "family", "weather_condition",
        "store_nbr", "cluster", "class"
    ]

    # Convert continuous features to numeric
    for col in train_df.columns:
        if col not in categorical_cols_to_exclude:
            try:
                train_df[col] = pd.to_numeric(train_df[col], errors='raise')
                test_df[col] = pd.to_numeric(test_df[col], errors='raise')
                source_domain_train[col] = pd.to_numeric(source_domain_train[col], errors='raise')
                target_domain_train[col] = pd.to_numeric(target_domain_train[col], errors='raise')
                df[col] = pd.to_numeric(df[col], errors='raise')
            except ValueError:
                pass

    # Cast boolean/binary indicators to string representation for classifier-based modeling
    binary_nodes = [
        "IsHoliday", "is_near_holiday", "Is_Christmas_Season", "Is_Summer",
        "Is_Month_Start", "Is_Month_End", "onpromotion", "perishable", "earthquake_impact"
    ]
    for col in binary_nodes:
        train_df[col] = train_df[col].astype(int).astype(str)
        test_df[col] = test_df[col].astype(int).astype(str)
        source_domain_train[col] = source_domain_train[col].astype(int).astype(str)
        target_domain_train[col] = target_domain_train[col].astype(int).astype(str)
        df[col] = df[col].astype(int).astype(str)

    # Cast nominal categoricals to string representation
    categorical_nodes = ["city", "state", "store_type", "family", "weather_condition", "store_nbr", "cluster", "class"]
    for col in categorical_nodes:
        train_df[col] = train_df[col].astype(str)
        test_df[col] = test_df[col].astype(str)
        source_domain_train[col] = source_domain_train[col].astype(str)
        target_domain_train[col] = target_domain_train[col].astype(str)
        df[col] = df[col].astype(str)

    classifier_nodes = binary_nodes + categorical_nodes
    print(f"✓ Preprocessing complete (Classifier nodes: {len(classifier_nodes)})")

except Exception as e:
    print(f"ERROR: Preprocessing failed: {e}")
    raise


# %%
print("\nPART 4 & 5: CAUSAL GRAPH ANALYSIS & BUILDING")

# Build the base feature graph and retrieve structural groups using the external utility
feature_graph, causal_groups, macro_graph = build_feature_graph(train_df.columns)

# Since there are source data in train set, there is no need to remove the edge between
# domain split variable or the intervention variable and sales node

# %%
print("\nPART 6: FITTING MIXED STRUCTURAL CAUSAL MODEL (ON POOLED TRAIN DATA)")

# Instantiate Structural Causal Model over feature-level DAG
scm = gcm.StructuralCausalModel(feature_graph)

try:
    # Set up the internal causal mechanisms (LGBM) using the external utility
    setup_mechanisms(scm, feature_graph, classifier_nodes, categorical_nodes, lgb_params)
    print("Fitting SCM on Dtrain (90% Normal Days + 10% Christmas Days)...")

    # The SCM is trained directly on the mixed dataset, automatically
    # learning regular and holiday behaviors simultaneously.
    gcm.fit(scm, train_df.fillna(0))
    print("✓ Mixed SCM fit complete")
except Exception as e:
    print(f"ERROR: Failed to fit SCM: {e}")
    raise

# %%
print("\nPART 7.5: TARGETED REGION ANALYSIS & RULE EXTRACTION")

# 1. Ordinal Encoding for Tree (Crucial so rule names match SCM nodes exactly)
X_src_ord = source_domain_train.drop(columns=['unit_sales']).copy()
X_adapt_ord = target_domain_train.drop(columns=['unit_sales']).copy()

cat_cols_present = [c for c in classifier_nodes if c in X_src_ord.columns]

if cat_cols_present:
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    oe.fit(pd.concat([X_src_ord[cat_cols_present], X_adapt_ord[cat_cols_present]]))

    X_src_ord[cat_cols_present] = oe.transform(X_src_ord[cat_cols_present])
    X_adapt_ord[cat_cols_present] = oe.transform(X_adapt_ord[cat_cols_present])

y_src = source_domain_train['unit_sales'].values
y_adapt = target_domain_train['unit_sales'].values

# 2. Shared Reweighting & Shift Calculation
wA, wB, _, _ = shared_reweight(X_src_ord.values, X_adapt_ord.values, K=8)

src_model_ra = LGBMRegressor(**lgb_params).fit(X_src_ord.values, y_src, sample_weight=wA)
adapt_model_ra = LGBMRegressor(**lgb_params).fit(X_adapt_ord.values, y_adapt, sample_weight=wB)

pred_src_adapt = src_model_ra.predict(X_adapt_ord.values)
pred_tgt_adapt = adapt_model_ra.predict(X_adapt_ord.values)
shift_y_x = np.abs(pred_src_adapt - pred_tgt_adapt)

# 3. Fit Risk Region Tree on Ordinal Data
feature_names_ord = X_adapt_ord.columns.tolist()
region_tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=CONFIG['random_seed'])
region_tree.fit(X_adapt_ord.values, shift_y_x, sample_weight=wB)

# 4. Extract Rules and Filter Adaptation Data (Target Domain Train)
high_shift_regions = extract_high_shift_rules(region_tree, feature_names_ord, threshold_percentile=50)
rule_features = set()

valid_rules = ["(" + " & ".join(r[0]) + ")" for r in high_shift_regions if len(r[0]) > 0]
if valid_rules:
    query_str = " | ".join(valid_rules)
    print(f"\nCombined High-Shift Rules ({len(valid_rules)} regions): {query_str}")
    rule_features = set(re.findall(r"\`([^\`]+)\`", query_str))
    targeted_indices = X_adapt_ord.query(query_str).index
    targeted_adaptation_df = target_domain_train.iloc[targeted_indices].copy().reset_index(drop=True)
else:
    targeted_adaptation_df = target_domain_train.copy()

if len(targeted_adaptation_df) == 0:
    print("Warning: Rule returned empty subset. Falling back to full target_domain_train.")
    targeted_adaptation_df = target_domain_train.copy()

# %%
print("\nPART 8 & 9: SYNTHETIC AND HYBRID DATA GENERATION")

print("\nExecuting Intervention: Changing days to Christmas (Is_Christmas_Season = 1)...")
print("Executing Aligned Intervention: Changing days to Christmas (Is_Christmas_Season = 1) with correct Dates...")

num_synthetic_samples = min(150000, len(target_df))

# Sample FROM THE TARGETED REGION instead of the uniform target domain train set
sampled_target = targeted_adaptation_df.sample(n=num_synthetic_samples, replace=True, random_state=CONFIG['random_seed'])

aligned_month_sin = sampled_target['Month_sin'].values
aligned_month_cos = sampled_target['Month_cos'].values
aligned_week_sin = sampled_target['WeekOfYear_sin'].values
aligned_week_cos = sampled_target['WeekOfYear_cos'].values
aligned_christmas = sampled_target['Is_Christmas_Season'].values
aligned_year_progress = sampled_target['Year_Progress'].values
aligned_month_progress = sampled_target['Month_Progress'].values
aligned_holiday = sampled_target['IsHoliday'].values
aligned_near_holiday = sampled_target['is_near_holiday'].values
aligned_holiday_prox = sampled_target['holiday_proximity'].values
aligned_hol_weight = sampled_target['holiday_weight'].values

iter_month_sin = itertools.cycle(aligned_month_sin)
iter_month_cos = itertools.cycle(aligned_month_cos)
iter_week_sin = itertools.cycle(aligned_week_sin)
iter_week_cos = itertools.cycle(aligned_week_cos)
iter_christmas = itertools.cycle(aligned_christmas)
iter_year_progress = itertools.cycle(aligned_year_progress)
iter_month_progress = itertools.cycle(aligned_month_progress)
iter_holiday = itertools.cycle(aligned_holiday)
iter_near_holiday = itertools.cycle(aligned_near_holiday)
iter_hol_prox = itertools.cycle(aligned_holiday_prox)
iter_hol_weight = itertools.cycle(aligned_hol_weight)

def int_month_sin(x): return next(iter_month_sin)
def int_month_cos(x): return next(iter_month_cos)
def int_week_sin(x): return next(iter_week_sin)
def int_week_cos(x): return next(iter_week_cos)
def int_christmas(x): return next(iter_christmas)
def int_year_progress(x): return next(iter_year_progress)
def int_month_progress(x): return next(iter_month_progress)
def int_holiday(x): return next(iter_holiday)
def int_near_holiday(x): return next(iter_near_holiday)
def int_hol_prox(x): return next(iter_hol_prox)
def int_hol_weight(x): return next(iter_hol_weight)


interventions_dict = {
    'Month_sin': int_month_sin,
    'Month_cos': int_month_cos,
    'WeekOfYear_sin': int_week_sin,
    'WeekOfYear_cos': int_week_cos,
    'Is_Christmas_Season': int_christmas,
    'Year_Progress': int_year_progress,
    'Month_Progress': int_month_progress,
    'IsHoliday': int_holiday,
    'is_near_holiday': int_near_holiday,
    'holiday_proximity': int_hol_prox,
    'holiday_weight': int_hol_weight,
}

def create_intervention_func(values):
    iterator = itertools.cycle(values)
    return lambda x: next(iterator)


# --- DYNAMIC RULE-BASED SCM INTERVENTIONS ---
print("\nApplying Direct SCM Interventions from Region Analysis Rules:")
for feature in rule_features:
    if feature in feature_graph.nodes and feature not in interventions_dict:
        # Intervene directly on the SCM node by forcing it to sample from the rule's distribution
        feature_vals = sampled_target[feature].values
        interventions_dict[feature] = create_intervention_func(feature_vals)
        print(f"  -> Added intervention node: do({feature} = [Rule-based distribution])")

print("\nGenerating synthetic data with paired Temporal & Holiday Interventions...")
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

print(f"\nTRAIN (Mixed) DATA STATS :")
print(f"  Mean: {train_df['unit_sales'].mean():.4f}")
print(f"  Std:  {train_df['unit_sales'].std():.4f}")

print(f"\nTEST (Mixed) DATA STATS :")
print(f"  Mean: {test_df['unit_sales'].mean():.4f}")
print(f"  Std:  {test_df['unit_sales'].std():.4f}")

# Evaluation on Test Set
print("\nEvaluation on Mixed Test Set ...")

X_test = test_df.drop(columns=['unit_sales'])
X_test = X_test[X_syn.columns]
for col in classifier_nodes:
    if col in X_test.columns:
        X_test[col] = pd.Categorical(X_test[col].astype(str), categories=X_syn[col].cat.categories)
y_test = test_df['unit_sales']

y_pred = ml_model_syn.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred)

print(f"Prediction Results on Test Set (Synthetic Model):")
print(f"  - Mean Absolute Error (MAE): {mae:.2f}")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}")
print(f"  - R²: {r2:.2f}")

print(f"✓ Synthetic Dataset Shape: {synthetic_dataset.shape}")

# 2. Hybrid Data Construction via Utility
hybrid_dataset = create_hybrid_dataset(
    source_df=train_df,
    synthetic_dataset=synthetic_dataset,
    original_df=df,
    classifier_nodes=classifier_nodes,
    target_col='unit_sales'
)
X_hybrid = hybrid_dataset.drop(columns=['unit_sales'])
y_hybrid = hybrid_dataset['unit_sales']
X_test = test_df.drop(columns=['unit_sales'])
X_test = X_test[X_hybrid.columns]
for col in classifier_nodes:
    if col in X_test.columns:
        X_test[col] = pd.Categorical(X_test[col].astype(str), categories=X_hybrid[col].cat.categories)
print("\nTraining ML Model on Hybrid Dataset...")
ml_model_hbr = LGBMRegressor(**lgb_params)
weights, wsyn, fidelity, preserved_ratio = get_label_aware_hybrid_weights(
    source_df=source_domain_train,
    adaptation_df=target_domain_train,
    synthetic_df=synthetic_dataset,
    feature_graph=feature_graph,
    target_col='Weekly_Sales',
    categorical_nodes=categorical_nodes,
    ml_model_syn=ml_model_syn,
    mixed_test=True
)
print(f"SCM Fidelity: {fidelity:.4f} | N_train: {len(train_df)} | N_syn: {len(synthetic_dataset)} | wsyn: {wsyn:.5f}")

ml_model_hbr.fit(X_hybrid, y_hybrid, sample_weight=weights, categorical_feature=categorical_nodes)

print("\nEvaluation of Hybrid Model on Mixed Test Set ...")
y_pred_hbr = ml_model_hbr.predict(X_test)

mae_hbr = mean_absolute_error(y_test, y_pred_hbr)
rmse_hbr = np.sqrt(mean_squared_error(y_test, y_pred_hbr))
r2_hbr = r2_score(y_test, y_pred_hbr)
mape_hbr = mean_absolute_percentage_error(y_test, y_pred_hbr)

print(f"Prediction Results on Test Set (Hybrid Model):")
print(f"  - Mean Absolute Error (MAE): {mae_hbr:.2f}")
print(f"  - Root Mean Squared Error (RMSE): {rmse_hbr:.2f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape_hbr:.2f}")
print(f"  - R²: {r2_hbr:.2f}")

# %%
print("\nPART 10: WHYSHIFT REGION ANALYSIS (DEGRADATION & RISK REGIONS)")

target_col = 'unit_sales'
n_whyshift = 100000
synth_sample = synthetic_dataset.sample(n=min(n_whyshift, len(synthetic_dataset)), random_state=CONFIG['random_seed'])
test_sample = test_df.sample(n=min(n_whyshift, len(test_df)), random_state=CONFIG['random_seed'])
train_sample = train_df.sample(n=min(n_whyshift, len(source_df)), random_state=CONFIG['random_seed'])
hybrid_sample = hybrid_dataset.sample(n=min(n_whyshift, len(hybrid_dataset)), random_state=CONFIG['random_seed'])

# 1. Test vs Synthetic
run_whyshift_region_analysis(
    df_source=synth_sample, df_target=test_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Synthetic", target_name="Target", plot_filename="FAV_TEST_SYNTHETIC_CHRISTMAS_MIXED_REGION_test.png"
)

# 2. Dtrain vs Synthetic
run_whyshift_region_analysis(
    df_source=train_sample, df_target=synth_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Dtrain", target_name="Synthetic", plot_filename="FAV_DTRAIN_SYNTHETIC_CHRISTMAS_MIXED_REGION_test.png"
)

# 3. Dtrain vs Hybrid
run_whyshift_region_analysis(
    df_source=train_sample, df_target=hybrid_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Dtrain", target_name="Hybrid", plot_filename="FAV_DTRAIN_HYBRID_CHRISTMAS_MIXED_REGION_test.png"
)

# 4. Hybrid vs Test
run_whyshift_region_analysis(
    df_source=hybrid_sample, df_target=test_sample,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Hybrid", target_name="Target", plot_filename="FAV_HYBRID_TEST_CHRISTMAS_MIXED_REGION_test.png"
)