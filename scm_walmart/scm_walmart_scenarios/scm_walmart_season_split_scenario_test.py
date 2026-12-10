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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import dowhy.gcm as gcm
from dowhy.gcm.fitting_sampling import fit_causal_model_of_target

from scm_walmart.custom_mape import custom_retail_mape

sys.path.append(str(project_root))
from utils_scm import (
    get_all_descendants,
    setup_mechanisms,
    generate_synthetic_data,
    create_hybrid_dataset,
    run_whyshift_region_analysis, load_checkpoint, save_checkpoint, get_size_normalized_weights,
    get_label_free_hybrid_weights
)

from scm_walmart.scm_walmart_graph_utils import build_feature_graph

config_path = project_root / "scm_walmart" / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

lgb_params = config["lgb_params"]

CONFIG = {
    'source_seasons': [1, 2, 4],  
    'target_seasons': [3],                         
    'random_seed': 42,
    'checkpoint_dir': './checkpoints_season',
}

# %%


# PART 1: DATA INGESTION & INITIAL FILTERING


print("PART 1: LOADING DATA & SETUP")

try:
    # Load observational data and eliminate redundant/collinear temporal variables
    CSV_PATH = project_root / "walmart_dataset" / "final_data_walmart.csv"
    df = pd.read_csv(CSV_PATH)
    df = df.drop(
        columns=["Date", "DayOfWeek", "Month", "WeekOfYear"],
        errors='ignore'
    )
    # Mean/Zero imputation for missing mechanisms
    #df = df.fillna(0)

    print(f"Dataset shape: {df.shape}")


except FileNotFoundError:
    print(
        "ERROR: Data file final_data_walmart.csv'not found!")
    raise


# PART 2: DOMAIN STRATIFICATION (TEMPORAL SHIFT FORMULATION)


print("PART 2: DOMAIN SHIFT SPLIT")

# Ensure intervention target (Season) is explicitly discrete
df['Season'] = df['Season'].astype(int)


source_df = df[df['Season'].isin([1, 2, 4])].copy()
target_df = df[df['Season'].isin([3])].copy()

# Partition the Target Domain into an Adaptation set (for structural updating)
# and a Holdout test set (for rigorous OOD evaluation)
adaptation_df, holdout_test_df = train_test_split(
    target_df,
    test_size=0.20,
    random_state=CONFIG['random_seed']
)
adaptation_df = adaptation_df.reset_index(drop=True)
holdout_test_df = holdout_test_df.reset_index(drop=True)

print(f"Train domain: {CONFIG['source_seasons']}")
print(f"Train shape: {source_df.shape}")
print(f"\nTest domain: {CONFIG['target_seasons']}")
print(f"Adaptation set shape (for refit): {adaptation_df.shape}")
print(f"Holdout Test shape (for evaluation): {holdout_test_df.shape}")

# Invariant assertion: Verify strict temporal isolation between domains
assert (source_df['Season'].isin([1, 2, 4])).all(), "Train set contains Season = 3!"
assert (adaptation_df['Season'] == 3).all(), "Adaptation set contains Season = 1 2 4!"
assert (holdout_test_df['Season'] == 3).all(), "Holdout set contains Season = 1 2 4!"

# %%


# PART 3: FEATURE TRANSFORMATION AND DATA TYPE ENFORCEMENT


print("PART 3: PREPROCESSING")


try:
    categorical_cols_to_exclude = [
        "city", "Type", "weather_condition",
        "Store", "Dept"
    ]

    for col in source_df.columns:
        if col not in categorical_cols_to_exclude:
            try:
                source_df[col] = pd.to_numeric(source_df[col], errors='raise')
                adaptation_df[col] = pd.to_numeric(adaptation_df[col], errors='raise')
                holdout_test_df[col] = pd.to_numeric(holdout_test_df[col], errors='raise')
                df[col] = pd.to_numeric(df[col], errors='raise')
            except ValueError as e:
                pass

    binary_nodes = ["IsHoliday", "is_near_holiday", "Is_Christmas_Season","Is_Summer","Is_Month_Start","Is_Month_End"]
    for col in binary_nodes:
        source_df[col] = source_df[col].astype(int).astype(str)
        adaptation_df[col] = adaptation_df[col].astype(int).astype(str)
        holdout_test_df[col] = holdout_test_df[col].astype(int).astype(str)
        df[col] = df[col].astype(int).astype(str)

    categorical_nodes = ["Type", "weather_condition", "Store", "Dept", "city"]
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


# SURGICAL EDGE REMOVAL FOR TEMPORAL CAUSAL VALIDATION
#
# We deliberately remove the direct edges from the root temporal features
# (Month/Week) to the target variable (Weekly_Sales).
#
# WHY: Since our intervention (domain shift) originates at the Month/Week level,
# leaving direct shortcuts to Sales would allow the SCM to lazily bypass the
# true physical mechanisms. By cutting these direct links but intentionally
# KEEPING the 'Season -> Weekly_Sales' edge intact, we force the causal
# information to flow through proper intermediate mediators (Date -> Season -> Sales).
# This ensures we test if the SCM has genuinely learned the structural mechanics
# of the market (i.e., how time shifts the season, and how the season drives sales).

edges_to_remove = [
    ('Month_sin', 'Weekly_Sales'),
    ('Month_cos', 'Weekly_Sales'),
    ('Season_sin', 'Weekly_Sales'),
    ('Season_cos', 'Weekly_Sales'),
    ('WeekOfYear_sin', 'Weekly_Sales'),
    ('WeekOfYear_cos', 'Weekly_Sales'),
    ('Is_Summer', 'Weekly_Sales'),
    ('Year_Progress', 'Weekly_Sales'),
    ('Month_Progress', 'Weekly_Sales')
]

for src, tgt in edges_to_remove:
    if feature_graph.has_edge(src, tgt):
        feature_graph.remove_edge(src, tgt)

# Identify causal descendants impacted by the domain shift
affected_groups = get_all_descendants(macro_graph, "Date_Features")
affected_feature_nodes = []
for group in affected_groups:
    affected_feature_nodes.extend(causal_groups[group])

print(f"Direct children of Date Features: {set(macro_graph.successors('Date_Features'))}")
print(f"Feature-level graph: {feature_graph.number_of_nodes()} nodes, {feature_graph.number_of_edges()} edges")

# %%
# print("PART 6: FITTING STRUCTURAL CAUSAL MODEL ON TRAINING DATA")
#
# scm = gcm.StructuralCausalModel(feature_graph)
#
# try:
#     setup_mechanisms(scm, feature_graph, classifier_nodes, categorical_nodes, lgb_params)
#     print(f"Fitting SCM on training data (Seasons {CONFIG['source_seasons']})...")
#     gcm.fit(scm, source_df.fillna(0))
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
#     if n in affected_feature_nodes and n != "Weekly_Sales"
# ]
#
# print(f"\nAdapting mechanisms to adaptation set ({len(nodes_to_refit)} nodes)...")
# try:
#     refit_count = 0
#     for node in nodes_to_refit:
#         try:
#             fit_causal_model_of_target(scm, node, adaptation_df.fillna(0))
#             refit_count += 1
#         except Exception as e:
#             print(f"Failed refit on {node}: {e}")
#     print(f"✓ Concept shift adaptation complete ({refit_count}/{len(nodes_to_refit)} nodes)")
# except Exception as e:
#     print(f"ERROR: Domain adaptation failed: {e}")
#     raise


CHECKPOINT_DIR = project_root / "checkpoints" / "walmart_season"
STAGE_NAME = "season_adapted"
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
        gcm.fit(scm, source_df.fillna(0))
        print("✓ Initial fit complete")
    except Exception as e:
        print(f"ERROR: Failed to fit SCM: {e}")
        raise

    print("PART 7: SUPERVISED DOMAIN ADAPTATION")
    ordered_nodes = list(nx.topological_sort(feature_graph))
    nodes_to_refit = [
        n for n in ordered_nodes
        if n in affected_feature_nodes and n != "Weekly_Sales"
    ]

    print(f"\nAdapting mechanisms to adaptation set ({len(nodes_to_refit)} nodes)...")
    try:
        refit_count = 0
        for node in nodes_to_refit:
            try:
                fit_causal_model_of_target(scm, node, adaptation_df.fillna(0))
                refit_count += 1
            except Exception as e:
                print(f"Failed refit on {node}: {e}")
        print(f"✓ Concept shift adaptation complete ({refit_count}/{len(nodes_to_refit)} nodes)")
    except Exception as e:
        print(f"ERROR: Domain adaptation failed: {e}")
        raise

    sales_parents = sorted(list(feature_graph.predecessors("Weekly_Sales")))
    save_checkpoint(
        scm=scm,
        feature_graph=feature_graph,
        parents=sales_parents,
        metrics={},
        checkpoint_dir=CHECKPOINT_DIR,
        stage_name=STAGE_NAME
    )

# %%
print("PART 7 & 8: SYNTHETIC AND HYBRID DATA GENERATION")


# 1. Why use Paired/Aligned Arrays instead of independent random sampling?
#    Cyclical features (sin/cos) are geometrically coupled. Independent sampling
#    could fatally mix the sine of June with the cosine of December, creating
#    non-existent temporal paradoxes. By bootstrapping authentic, complete rows
#    from the Target Domain, we inject perfectly synchronized time-coordinates.
#    The SCM is thus forced to generate counterfactuals around 100% realistic,
#    chronologically coherent dates.

num_synthetic_samples = len(target_df)


sampled_target = adaptation_df.sample(n=num_synthetic_samples, replace=True, random_state=CONFIG['random_seed'])

aligned_month_sin = sampled_target['Month_sin'].values
aligned_month_cos = sampled_target['Month_cos'].values

aligned_week_sin = sampled_target['WeekOfYear_sin'].values if 'WeekOfYear_sin' in target_df else None
aligned_week_cos = sampled_target['WeekOfYear_cos'].values if 'WeekOfYear_cos' in target_df else None

aligned_season_sin = sampled_target['Season_sin'].values
aligned_season_cos = sampled_target['Season_cos'].values
aligned_year_progress = sampled_target['Year_Progress'].values
aligned_month_progress = sampled_target['Month_Progress'].values
aligned_is_summer = sampled_target['Is_Summer'].values

iter_month_sin = itertools.cycle(aligned_month_sin)
iter_month_cos = itertools.cycle(aligned_month_cos)
iter_week_sin = itertools.cycle(aligned_week_sin) if aligned_week_sin is not None else None
iter_week_cos = itertools.cycle(aligned_week_cos) if aligned_week_cos is not None else None
iter_season_sin = itertools.cycle(aligned_season_sin)
iter_season_cos = itertools.cycle(aligned_season_cos)
iter_year_progress = itertools.cycle(aligned_year_progress)
iter_month_progress = itertools.cycle(aligned_month_progress)
iter_is_summer = itertools.cycle(aligned_is_summer)

def intervention_month_sin(x): return next(iter_month_sin)
def intervention_month_cos(x): return next(iter_month_cos)
def intervention_week_sin(x): return next(iter_week_sin) if iter_week_sin is not None else None
def intervention_week_cos(x): return next(iter_week_cos) if iter_week_cos is not None else None
def intervention_season_sin(x): return next(iter_season_sin)
def intervention_season_cos(x): return next(iter_season_cos)
def intervention_year_progress(x): return next(iter_year_progress)
def intervention_month_progress(x): return next(iter_month_progress)
def intervention_is_summer(x): return next(iter_is_summer)
interventions_dict = {
    'Month_sin': intervention_month_sin,
    'Month_cos': intervention_month_cos,
    'WeekOfYear_sin': intervention_week_sin,
    'WeekOfYear_cos': intervention_week_cos,
    'Season_sin': intervention_season_sin,
    'Season_cos': intervention_season_cos,
    'Is_Summer': intervention_is_summer,
    'Year_Progress': intervention_year_progress,
    'Month_Progress': intervention_month_progress
}
print("\nGenerating synthetic data with paired Temporal & Season(sin/cos) Interventions...")
clip_cols = ['Weekly_Sales', 'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']

synthetic_dataset = generate_synthetic_data(
    scm=scm,
    interventions_dict=interventions_dict,
    num_samples=num_synthetic_samples,
    original_df=df,
    classifier_nodes=classifier_nodes,
    target_col='Weekly_Sales',
    clip_cols=clip_cols
)
from dowhy.graph import get_ordered_predecessors

sales_parents = get_ordered_predecessors(scm.graph, 'Weekly_Sales')
sales_mech = scm.causal_mechanism('Weekly_Sales')
X_syn_parents = synthetic_dataset[sales_parents].to_numpy()
clean_sales = sales_mech.prediction_model.predict(X_syn_parents).flatten()
synthetic_dataset['Weekly_Sales'] = np.clip(clean_sales, a_min=0, a_max=None)
print(f"Denoised Synthetic Weekly_Sales Mean: {synthetic_dataset['Weekly_Sales'].mean():.2f}")

real = set(map(tuple, df[['Store','Dept']].astype(str).values))
syn = synthetic_dataset[['Store','Dept']].astype(str).apply(tuple, axis=1)
print("% impossible Store-Dept combos:", (~syn.isin(real)).mean()*100)
print("max Types per Store in synthetic:", synthetic_dataset.groupby('Store')['Type'].nunique().max())

print("first check")
for c in interventions_dict:
    print(c, synthetic_dataset[c].nunique())
print("second check")
for c in interventions_dict:
    print(c, synthetic_dataset[c].nunique(), adaptation_df[c].nunique())


print("\nTrain ML model on Synthetic Dataset...")

# Extrapolate functional mapping strictly via the synthetically generated Interventional distribution
X_syn = synthetic_dataset.drop(columns=['Weekly_Sales'])
y_syn = synthetic_dataset['Weekly_Sales']

ml_model_syn = LGBMRegressor(**lgb_params)
ml_model_syn.fit(X_syn, y_syn, categorical_feature=categorical_nodes)

print(f"\nTRAIN DATA STATS :")
print(f"  Mean: {source_df['Weekly_Sales'].mean():.4f}")
print(f"  Std:  {source_df['Weekly_Sales'].std():.4f}")

print(f"\nTESTDATA STATS :")
print(f"  Mean: {holdout_test_df['Weekly_Sales'].mean():.4f}")
print(f"  Std:  {holdout_test_df['Weekly_Sales'].std():.4f}")
# %%

print("\nEvaluation on Test Set ...")

# Format out-of-distribution Target set features for unbiased evaluation
X_test = holdout_test_df.drop(columns=['Weekly_Sales'])
X_test = X_test[X_syn.columns]
for col in classifier_nodes:
    if col in X_test.columns:
        X_test[col] = pd.Categorical(X_test[col].astype(str), categories=X_syn[col].cat.categories)
y_test = holdout_test_df['Weekly_Sales']

# Generate predictions utilizing the SCM-synthesized target model
y_pred = ml_model_syn.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = custom_retail_mape(y_test, y_pred)

print(f"Prediction Results on Test Set:")
print(f"  - Mean Absolute Error (MAE): {mae:.2f}")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}")
print(f"  - R²: {r2:.2f}")

results_df = pd.DataFrame({
    'Season': holdout_test_df['Season'].values,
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
    target_col='Weekly_Sales'
)

print(df['IsHoliday'].unique(), source_df['IsHoliday'].unique())
print(synthetic_dataset[classifier_nodes].isna().mean())
print(X_test[classifier_nodes].isna().mean())
print(hybrid_dataset[classifier_nodes].isna().mean())


X_hybrid = hybrid_dataset.drop(columns=['Weekly_Sales'])
y_hybrid = hybrid_dataset['Weekly_Sales']

print("\nTraining ML Model on Hybrid Dataset...")
ml_model_hbr = LGBMRegressor(**lgb_params)


weights, wsyn, auc, preserved_ratio = get_label_free_hybrid_weights(
    source_df=source_df,
    adaptation_df=adaptation_df,
    synthetic_df=synthetic_dataset,
    feature_graph=feature_graph,
    target_col='Weekly_Sales',
    categorical_nodes=categorical_nodes
)
print(f"Domain AUC: {auc:.4f} | Preserved Shift: {preserved_ratio:.3f} | wsyn: {wsyn:.5f}")
ml_model_hbr.fit(
    X_hybrid,
    y_hybrid,
    sample_weight=weights,
    categorical_feature=categorical_nodes
)

# weights, wsyn = get_size_normalized_weights(
#     n_source=len(source_df),
#     n_synthetic=len(synthetic_dataset),
#     base_weight=0.001
# )
# print(f"N_src: {len(source_df)} | N_syn: {len(synthetic_dataset)} | wsyn: {wsyn:.5f}") #0.004
#
# ml_model_hbr.fit(X_hybrid, y_hybrid, sample_weight=weights, categorical_feature=categorical_nodes)
print(f"\nTRAIN DATA STATS :")
print(f"  Mean: {source_df['Weekly_Sales'].mean():.4f}")
print(f"  Std:  {source_df['Weekly_Sales'].std():.4f}")

print(f"\nTESTDATA STATS :")
print(f"  Mean: {holdout_test_df['Weekly_Sales'].mean():.4f}")
print(f"  Std:  {holdout_test_df['Weekly_Sales'].std():.4f}")
print("\nEvaluation on Test Set ...")

X_test = holdout_test_df.drop(columns=['Weekly_Sales'])
X_test = X_test[X_hybrid.columns]
for col in classifier_nodes:
    if col in X_test.columns:
        X_test[col] = pd.Categorical(X_test[col].astype(str), categories=X_hybrid[col].cat.categories)
y_test = holdout_test_df['Weekly_Sales']

y_pred = ml_model_hbr.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = custom_retail_mape(y_test, y_pred)
print(f"\nPrediction Results:")
print(f"  - Mean Absolute Error (MAE): {mae:.2f}")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}")
print(f"  - R²: {r2:.2f}")

results_df = pd.DataFrame({
    'Season': holdout_test_df['Season'].values,
    'Actual_Sales': y_test.values,
    'Predicted_Sales': y_pred
}).head(10)

print("\nFirst 10 predictions:")
print(results_df)


# %%
print("PART 10: WHYSHIFT REGION ANALYSIS (DEGRADATION & RISK REGIONS)")

target_col = 'Weekly_Sales'

# 1. Target vs Synthetic
run_whyshift_region_analysis(
    df_source=synthetic_dataset, df_target=holdout_test_df,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Synthetic", target_name="Target", plot_filename="WALMART_TARGET_SYNTHETIC_SEASON_REGION_test.png"
)

# 2. Source vs Synthetic
run_whyshift_region_analysis(
    df_source=source_df, df_target=synthetic_dataset,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Source", target_name="Synthetic", plot_filename="WALMART_SOURCE_SYNTHETIC_SEASON_REGION_test.png"
)

# 3. Source vs Hybrid
run_whyshift_region_analysis(
    df_source=source_df, df_target=hybrid_dataset,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Source", target_name="Hybrid", plot_filename="WALMART_SOURCE_HYBRID_SEASON_REGION_test.png"
)

# 4. Hybrid vs Target
run_whyshift_region_analysis(
    df_source=hybrid_dataset, df_target=holdout_test_df,
    target_col=target_col, categorical_nodes=categorical_nodes, lgb_params=lgb_params,
    source_name="Hybrid", target_name="Target", plot_filename="WALMART_HYBRID_TARGET_SEASON_REGION_test.png"
)
