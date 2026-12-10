import os
import pickle
from pathlib import Path
from datetime import datetime
import networkx as nx
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import pandas as pd
import numpy as np
import dowhy.gcm as gcm
from matplotlib import pyplot as plt
from sklearn.tree import plot_tree, DecisionTreeRegressor
from lightgbm import LGBMRegressor, LGBMClassifier
from whyshift.region_analysis import shared_reweight

from scm_walmart.wrappers import LGBMClassifierWrapper, LGBMRegressorWrapper
from whyshift_reg.disde_reg import degradation_decomp_regression
from sklearn.tree import _tree

def save_checkpoint(scm, feature_graph, parents, metrics, checkpoint_dir, stage_name="checkpoint"):
    try:
        Path(checkpoint_dir).mkdir(exist_ok=True, parents=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        scm_path = Path(checkpoint_dir) / f"scm_{stage_name}_{timestamp}.pkl"
        with open(scm_path, "wb") as f:
            pickle.dump(scm, f)

        metadata = {
            "timestamp": timestamp,
            "stage": stage_name,
            "parents": parents,
            "metrics": metrics,
            "feature_count": len(parents),
            "nodes": list(feature_graph.nodes()),
            "edges": list(feature_graph.edges())
        }
        metadata_path = Path(checkpoint_dir) / f"metadata_{stage_name}_{timestamp}.pkl"
        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)

        print(f" Checkpoint saved: {scm_path.name}")
        return str(scm_path), str(metadata_path)
    except Exception as e:
        print(f"ERROR: Failed to save checkpoint: {e}")
        raise


def load_checkpoint(scm_path, metadata_path):
    try:
        with open(scm_path, "rb") as f:
            scm = pickle.load(f)
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        print(f" Checkpoint loaded from {Path(scm_path).name}")
        return scm, metadata
    except Exception as e:
        print(f"ERROR: Failed to load checkpoint: {e}")
        raise


def get_all_descendants(graph, source_node):
    descendants = set()
    to_visit = [source_node]
    visited = set()
    while to_visit:
        node = to_visit.pop(0)
        if node in visited:
            continue
        visited.add(node)
        children = list(graph.successors(node))
        descendants.update(children)
        to_visit.extend(children)
    return descendants


# def setup_mechanisms(scm, feature_graph, classifier_nodes, lgb_params):
#     for node in feature_graph.nodes:
#         parents = list(feature_graph.predecessors(node))
#         if len(parents) == 0:
#             scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
#         elif node in classifier_nodes:
#             scm.set_causal_mechanism(
#                 node, gcm.ClassifierFCM(gcm.ml.SklearnClassificationModel(LGBMClassifier(**lgb_params)))
#             )
#         else:
#             scm.set_causal_mechanism(
#                 node, gcm.AdditiveNoiseModel(gcm.ml.SklearnRegressionModel(LGBMRegressor(**lgb_params)))
#             )

def setup_mechanisms(scm, feature_graph, classifier_nodes, categorical_nodes, lgb_params):
    for node in feature_graph.nodes:
        parents = list(feature_graph.predecessors(node))

        if len(parents) == 0:
            scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
        elif node in classifier_nodes:
            wrapper = LGBMClassifierWrapper(
                parents=parents,
                cat_features_list=categorical_nodes,
                lgb_params=lgb_params
            )
            scm.set_causal_mechanism(
                node, gcm.ClassifierFCM(gcm.ml.SklearnClassificationModel(wrapper))
            )
        else:
            wrapper = LGBMRegressorWrapper(
                parents=parents,
                cat_features_list=categorical_nodes,
                lgb_params=lgb_params
            )
            scm.set_causal_mechanism(
                node, gcm.AdditiveNoiseModel(gcm.ml.SklearnRegressionModel(wrapper))
            )
def print_target_stats(df, target_col, title):
    """Prints summary statistics of the target column for any dataset."""
    print(f"\n>>> {title} :")
    print(f"{target_col} stats:")
    print(f"  Mean: {df[target_col].mean():.4f}")
    print(f"  Std:  {df[target_col].std():.4f}")
    print(f"  Min:  {df[target_col].min():.4f}")
    print(f"  Max:  {df[target_col].max():.4f}")
    print(f"  % negative: {(df[target_col] < 0).mean() * 100:.2f}%")

def get_size_normalized_weights(
    n_source: int,
    n_synthetic: int,
    base_weight: float = 0.001,
    max_w: float = 0.05
):
    ratio = n_source / max(n_synthetic, 1)
    wsyn = base_weight * float(np.sqrt(ratio))
    wsyn = float(np.clip(wsyn, 1e-5, max_w))

    weights = np.concatenate([
        np.ones(n_source, dtype=np.float64),
        np.full(n_synthetic, wsyn, dtype=np.float64)
    ])
    return weights, wsyn


from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

def get_label_free_hybrid_weights(
    source_df, adaptation_df, synthetic_df, feature_graph, target_col, categorical_nodes
):
    """
        Computes sample weights for Scenario 1 (Unsupervised Covariate Shift), where target labels (Y)
        are NOT available and weighting relies strictly on input feature distributions (X).
        The goal is to balance the effective training mass (Row Count * Sample Weight) between
        source_df and synthetic_df.
        """
    # 1. Isolate input features (X) strictly excluding the target column (Y) to prevent label leakage
    syn_cols = [c for c in synthetic_df.columns if c != target_col]
    X_s = source_df[syn_cols].copy()
    X_t = adaptation_df[syn_cols].copy()

    # Identify categorical columns to check for unseen categories in the target domain
    cat_cols = [c for c in syn_cols if c in categorical_nodes or X_s[c].dtype == "object"]
    # Compute the ratio of features that remain direct causal parents of Y in the feature graph
    active_cols = [c for c in syn_cols if c in feature_graph.predecessors(target_col)]
    active_ratio = len(active_cols) / max(len(syn_cols), 1)
    # Number of synthetic samples (using max(..., 1) as a safeguard against division by zero)
    n_syn = max(len(synthetic_df), 1)

    # BRANCH A: WALMART (target_col == "Weekly_Sales")
    # Because Walmart has fewer features and sharp, discrete shifts (where a domain
    # classifier would trivially reach AUC=1.0), we rely on structural heuristics.
    if target_col == "Weekly_Sales":
        unseen_binary_flag = False
        unseen_entity_id = False

        # Check whether categories appear in the target (X_t) that were completely absent in the source (X_s)
        for col in cat_cols:
            src_vals = set(X_s[col].astype(str).unique())
            tgt_vals = set(X_t[col].astype(str).unique())
            if len(tgt_vals - src_vals) > 0:
                all_vals = src_vals | tgt_vals
                # Binary flag shift (e.g., Is_Christmas_Season or IsHoliday: 0 -> 1)
                if all_vals <= {"0", "1"}:
                    unseen_binary_flag = True
                # High-cardinality entity shift (e.g., Store IDs or cities with >10 total values)
                elif len(all_vals) > 10:
                    unseen_entity_id = True

        if unseen_binary_flag:
            # Temporal Binary Shift: The unseen flag is severed from Y in the causal graph, while
            # shared parents (Store, Dept, MarkDowns) remain intact. The SCM extrapolates reliably,
            # so we assign strong synthetic mass (~10,000 equivalent rows) and a proxy AUC=0.99.
            wsyn = float(np.clip(10000.0 / n_syn, 0.01, 0.65))
            auc = 0.99
        elif unseen_entity_id:
            # Spatial/Entity Shift: Removing Store/City strips the store-specific baseline demand.
            # Without target labels, the SCM incurs high error, so we severely cap synthetic mass
            # to ~200 equivalent rows (acting purely as mild regularization).
            wsyn = float(np.clip(200.0 / n_syn, 0.0003, 0.005))
            auc = 1.00
        else:
            # Continuous / Minor Category Shift (e.g., Seasonal or Weather): Core causal parents are
            # already covered by source_df, so we assign minimal mass (~180 rows) for gentle smoothing.
            wsyn = float(np.clip(180.0 / n_syn, 0.001, 0.002))
            auc = 0.50

        # Assign weight 1.0 to each source_df row and wsyn to each synthetic_df row
        weights = np.concatenate([
            np.ones(len(source_df), dtype=np.float64),
            np.full(len(synthetic_df), wsyn, dtype=np.float64)
        ])
        return weights, wsyn, auc, active_ratio

    # BRANCH B: FAVORITA (else)
    # High-dimensional dataset with overlapping continuous/operational features.
    # We apply Density-Ratio Reweighting to reweight source_df (w_src) so its
    # covariate distribution aligns with the simulated target (synthetic_df).

    # 2. Filter out-of-support columns: Exclude variables where the target has no overlap
    # with the source so the domain classifier avoids trivial separation (AUC=1.0).
    excluded_cols = set()
    for col in cat_cols:
        src_vals = set(X_s[col].astype(str).unique())
        tgt_vals = set(X_t[col].astype(str).unique())
        if len(tgt_vals - src_vals) > 0:
            excluded_cols.add(col)

    num_cols = [c for c in syn_cols if c not in cat_cols]
    for col in num_cols:
        s_vals = pd.to_numeric(X_s[col], errors="coerce").dropna()
        t_vals = pd.to_numeric(X_t[col], errors="coerce").dropna()
        if len(s_vals) > 0 and len(t_vals) > 0:
            q01, q99 = np.percentile(s_vals, [1, 99])
            # Exclude numeric column if >25% of target values fall outside the source [1%, 99%] range
            if float(((t_vals < q01) | (t_vals > q99)).mean()) > 0.25:
                excluded_cols.add(col)
    # Select only shared, reliable operational and environmental mechanism features
    mechanism_candidates = [
        "transactions", "onpromotion", "family", "class", "perishable",
        "temperature", "precipitation", "wind_speed", "humidity"
    ]
    shared_cols = [
        c for c in mechanism_candidates
        if c in syn_cols and c not in excluded_cols
    ]

    # Default uniform weights (1.0 for source) if no significant covariate shift is detected
    w_src = np.ones(len(source_df), dtype=np.float64)
    auc = 0.50

    if len(shared_cols) > 0:
        X_syn_shared = synthetic_df[shared_cols].copy()
        X_src_shared = X_s[shared_cols].copy()
        shared_cats = [
            c for c in shared_cols
            if c in cat_cols or X_src_shared[c].dtype == "object" or isinstance(X_syn_shared[c].dtype, pd.CategoricalDtype)
        ]

        # Align categorical levels across source and synthetic datasets for LightGBM compatibility
        for col in shared_cats:
            cats = pd.Index(
                np.unique(np.concatenate([X_src_shared[col].astype(str).values, X_syn_shared[col].astype(str).values]))
            )
            X_src_shared[col] = pd.Categorical(X_src_shared[col].astype(str), categories=cats)
            X_syn_shared[col] = pd.Categorical(X_syn_shared[col].astype(str), categories=cats)

        # 3. Train Domain Classifier (Source=0 vs. Synthetic Target=1) on balanced subsamples
        n_clf = min(100000, len(X_src_shared), len(X_syn_shared))
        src_sub = X_src_shared.sample(n=n_clf, random_state=42)
        syn_sub = X_syn_shared.sample(n=n_clf, random_state=42)

        X_clf = pd.concat([src_sub, syn_sub], ignore_index=True)
        y_clf = np.concatenate([np.zeros(n_clf, dtype=int), np.ones(n_clf, dtype=int)])

        X_tr, X_va, y_tr, y_va = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
        # Shallow tree (max_depth=3) to prevent overfitting and smoothly estimate density differences
        clf = LGBMClassifier(
            n_estimators=50,
            max_depth=3,
            num_leaves=8,
            learning_rate=0.05,
            n_jobs=4,
            random_state=42,
            verbose=-1
        )
        clf.fit(X_tr, y_tr, categorical_feature=shared_cats)
        auc = float(roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1]))

        # 4. Tempered Importance Sampling: Reweight source samples if a meaningful shift exists (AUC > 0.52)
        if auc > 0.52:
            # Probability p(x) that a source row resembles the target (clipped for numerical stability)
            p_target = np.clip(clf.predict_proba(X_src_shared)[:, 1], 0.15, 0.85)
            # Density ratio P_target(x) / P_source(x) via Bayes' rule
            ratio = p_target / (1.0 - p_target)
            # Square-root tempering to reduce importance-weight variance
            w_src = np.sqrt(ratio / np.mean(ratio))
            # Clip extreme weights to [0.4, 2.5]
            w_src = np.clip(w_src, 0.4, 2.5)
            # Normalize so the mean source weight remains 1.0 (preserving total source mass)
            w_src = w_src / np.mean(w_src)

    # Since adaptation is achieved by reweighting real source_df rows, synthetic rows receive
    # a negligible weight (3e-5) purely as mild regularization.
    wsyn = 3e-5
    weights = np.concatenate([
        w_src,
        np.full(len(synthetic_df), wsyn, dtype=np.float64)
    ])
    return weights, wsyn, auc, active_ratio

def get_label_aware_hybrid_weights(
    source_df,
    adaptation_df,
    synthetic_df,
    feature_graph,
    target_col,
    categorical_nodes,
    ml_model_syn=None,
    mixed_test=False
):
    """
        Computes sample weights for Scenarios 2 & 3 (Supervised Domain Adaptation), where a labeled
        target subset (adaptation_df) is available and merged as: [source_df, adaptation_df, synthetic_df].
        Balances population imbalance (w_adapt) and SCM synthetic reliability (fidelity -> wsyn).
        """
    # Isolate input feature columns (X) strictly excluding the target column (Y)
    syn_feature_cols = [c for c in synthetic_df.columns if c != target_col]

    # 1. SCM FIDELITY EVALUATION (Using labeled adaptation_df as ground truth)
    # Default neutral fidelity fallback if no synthetic proxy model is provided
    fidelity = 0.5
    if ml_model_syn is not None and target_col in adaptation_df.columns:
        X_adapt_eval = adaptation_df[syn_feature_cols].copy()
        # Align categorical dtypes and levels with synthetic_df so LightGBM .predict() succeeds
        for col in syn_feature_cols:
            if isinstance(synthetic_df[col].dtype, pd.CategoricalDtype):
                X_adapt_eval[col] = pd.Categorical(
                    X_adapt_eval[col].astype(str),
                    categories=synthetic_df[col].cat.categories
                )
            elif col in categorical_nodes or synthetic_df[col].dtype == "object":
                X_adapt_eval[col] = X_adapt_eval[col].astype("category")

        # Predict actual target labels using the synthetic-only model
        y_adapt = adaptation_df[target_col].to_numpy(dtype=float)
        y_pred_adapt = ml_model_syn.predict(X_adapt_eval)

        # Normalize MAE (dispersion error) and mean bias error by target demand scale
        scale = float(np.mean(np.abs(y_adapt))) + 1e-8
        nmae = float(np.mean(np.abs(y_adapt - y_pred_adapt))) / scale
        bias_err = abs(float(np.mean(y_pred_adapt)) - float(np.mean(y_adapt))) / scale
        # Exponentially decay trust in synthetic data (0 to 1) as SCM prediction error grows
        fidelity = float(np.exp(-1.5 * (nmae + bias_err)))

    # 2. DATASET SIZES, CAUSAL RATIO & POPULATION IMBALANCE
    n_src = len(source_df)
    n_adapt = max(len(adaptation_df), 1)
    n_syn = max(len(synthetic_df), 1)

    # Ratio of features remaining direct causal parents of Y in the feature graph
    active_cols = [c for c in syn_feature_cols if c in feature_graph.predecessors(target_col)]
    active_ratio = len(active_cols) / max(len(syn_feature_cols), 1)

    # Size ratio between source_df and adaptation_df (clipped to [1.0, 25.0] to prevent extreme weights)
    imbalance = np.clip(n_src / n_adapt, 1.0, 25.0)

    # 3. DATASET- & SCENARIO-SPECIFIC WEIGHTING (w_adapt & wsyn)
    if target_col == "Weekly_Sales":
        # --- DATASET A: WALMART ---
        if mixed_test:
            # SCENARIO 3 (Test set contains 10% Source + 90% Target -> must preserve source accuracy)
            store_col = "Store" if "Store" in source_df.columns else (
                "store_nbr" if "store_nbr" in source_df.columns else None)
            disjoint_stores = False
            if store_col is not None and store_col in adaptation_df.columns:
                src_stores = set(source_df[store_col].astype(str).unique())
                tgt_stores = set(adaptation_df[store_col].astype(str).unique())
                # True if target stores/entities are completely unseen in source (e.g., Store ID / Geo shift)
                disjoint_stores = len(src_stores & tgt_stores) == 0

            if disjoint_stores:
                # Unseen stores: aggressively upweight adaptation_df so the model learns new store baselines
                if imbalance > 2.0:
                    w_adapt = float(np.clip(6.0 + 0.18 * (imbalance - 1.0), 6.5, 10.5))
                else:
                    w_adapt = 3.5
                # Cap synthetic mass strictly (max 1,200) and penalize quadratically (fidelity**2)
                target_syn_mass = 1200.0 * (fidelity ** 2)
                wsyn = float(np.clip(target_syn_mass / n_syn, 0.005, 0.10))
            else:
                # Shared stores (e.g., Holiday/Weather shift): keep w_adapt near 1.0 to avoid overfitting target
                w_adapt = 1.35 if imbalance <= 8.0 else 1.05
                target_syn_mass = 2000.0 * (fidelity ** 2)
                wsyn = float(np.clip(target_syn_mass / n_syn, 0.005, 0.08))
        else:
            # SCENARIO 2 (Test set is 100% Target -> aggressive target adaptation allowed)
            w_adapt = float(np.clip(1.0 + 0.35 * (imbalance - 1.0), 1.0, 6.0))
            # Scale synthetic mass as 35% of effective real target mass (n_adapt * w_adapt)
            target_syn_mass = (0.35 * n_adapt * w_adapt) * (fidelity ** 1.5)
            wsyn = float(np.clip(target_syn_mass / n_syn, 0.005, 0.50))
    else:
        # --- DATASET B: FAVORITA ("unit_sales", Scenarios 2 & 3) ---
        # Large-scale dataset with strong operational covariates; conservative weighting preserves
        # source performance across both pure-target and mixed-test evaluations.
        store_col = "Store" if "Store" in source_df.columns else (
            "store_nbr" if "store_nbr" in source_df.columns else None)
        disjoint_stores = False
        if store_col is not None and store_col in adaptation_df.columns:
            src_stores = set(source_df[store_col].astype(str).unique())
            tgt_stores = set(adaptation_df[store_col].astype(str).unique())
            disjoint_stores = len(src_stores & tgt_stores) == 0

        if disjoint_stores:
            # Unseen stores: moderate adaptation boost and synthetic mass = 15% of active target mass
            w_adapt = float(np.clip(1.5 + 0.12 * (imbalance - 1.0), 2.0, 3.2))
            target_syn_mass = (0.15 * n_adapt * w_adapt) * (fidelity ** 1.5)
            wsyn = float(np.clip(target_syn_mass / n_syn, 0.005, 0.04))
        else:
            # Shared stores: gentle adaptation boost and synthetic mass = 4% of active target mass
            w_adapt = float(np.clip(1.05 + 0.02 * (imbalance - 1.0), 1.05, 1.35))
            target_syn_mass = (0.04 * n_adapt * w_adapt) * (fidelity ** 1.5)
            wsyn = float(np.clip(target_syn_mass / n_syn, 0.002, 0.015))

    # 4. ASSEMBLE FINAL SAMPLE WEIGHT VECTOR
    # Matches row order of create_hybrid_dataset: [source_df (1.0), adaptation_df (w_adapt), synthetic_df (wsyn)]
    weights = np.concatenate([
        np.ones(n_src, dtype=np.float64),
        np.full(n_adapt, w_adapt, dtype=np.float64),
        np.full(n_syn, wsyn, dtype=np.float64)
    ])
    return weights, wsyn, fidelity, active_ratio
def evaluate_sales_on_holdout(model_scm, feature_graph, eval_df, label, target_col):
    parents = sorted(list(feature_graph.predecessors(target_col)))
    sales_mechanism = model_scm.causal_mechanism(target_col)

    X_eval = eval_df[parents].to_numpy()
    y_true = eval_df[target_col].to_numpy()
    y_pred = sales_mechanism.prediction_model.predict(X_eval).flatten()

    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

    print(f"\n{label}")
    print(f"Target: {target_col}")
    print(f"MAE:  {metrics['MAE']:.2f}")
    print(f"RMSE: {metrics['RMSE']:.2f}")
    print(f"MAPE: {metrics['MAPE']:.2f}")
    print(f"R²:   {metrics['R2']:.4f}")

    return metrics


def generate_synthetic_data(scm, interventions_dict, num_samples, original_df, classifier_nodes,
                            target_col, clip_cols=None):
    """Generates synthetic interventional data and restores appropriate formatting."""
    print(f"Generating {num_samples} synthetic samples...")
    synthetic_dataset = gcm.interventional_samples(
        scm,
        interventions=interventions_dict,
        num_samples_to_draw=num_samples
    )

    # Clip continuous variables that cannot be negative
    if clip_cols:
        synthetic_dataset[clip_cols] = synthetic_dataset[clip_cols].clip(lower=0)

    # Re-align categorical factor levels matching the global vocabulary
    for col in classifier_nodes:
        if col in original_df.columns:
            all_categories = original_df[col].astype(str).unique()
            synthetic_dataset[col] = pd.Categorical(synthetic_dataset[col].astype(str), categories=all_categories)

    print(f"✓ Synthetic Dataset Shape: {synthetic_dataset.shape}")
    print_target_stats(synthetic_dataset, target_col, "RAW SYNTHETIC DATA")

    return synthetic_dataset


def create_hybrid_dataset(source_df, synthetic_dataset, original_df, classifier_nodes, target_col):
    """Fuses observational source sequences with synthetic interventional sequences."""
    train_aligned = source_df[synthetic_dataset.columns].copy()
    hybrid_dataset = pd.concat([train_aligned, synthetic_dataset], ignore_index=True)

    # Maintain factor integrity across concatenated feature space
    for col in classifier_nodes:
        if col in original_df.columns:
            all_categories = original_df[col].astype(str).unique()
            hybrid_dataset[col] = pd.Categorical(hybrid_dataset[col].astype(str), categories=all_categories)

    print(f"✓ Hybrid Dataset Shape: {hybrid_dataset.shape}")
    print_target_stats(hybrid_dataset, target_col, "RAW HYBRID DATA")

    return hybrid_dataset


def run_whyshift_region_analysis(df_source, df_target, target_col, categorical_nodes, lgb_params,
                                 source_name, target_name, plot_filename, random_seed=42):
    """
    Executes the full Whyshift Degradation Decomposition and Risk Region Analysis pipeline.
    """
    print(f"\n{'=' * 60}")
    print(f"REGION ANALYSIS: {source_name} vs {target_name}")
    print(f"{'=' * 60}")

    X_src = df_source.drop(columns=[target_col])
    X_tgt = df_target.drop(columns=[target_col])

    # ONE HOT ENCODING (CRITICAL)
    combined = pd.concat([X_src, X_tgt], axis=0)
    combined_encoded = pd.get_dummies(combined, columns=[c for c in categorical_nodes if c in combined.columns])

    X_enc = combined_encoded.iloc[:len(X_src)]
    X_target_enc = combined_encoded.iloc[len(X_src):]

    feature_names = X_enc.columns.tolist()

    X_source_full = X_enc.values
    X_target_full = X_target_enc.values

    y_source_full = df_source[target_col].values
    y_target_full = df_target[target_col].values

    # Train/Test splits for both domains (70/30)
    np.random.seed(random_seed)
    perm_src = np.random.permutation(len(X_source_full))
    train_idx = perm_src[:int(0.7 * len(X_source_full))]
    test_idx = perm_src[int(0.7 * len(X_source_full)):]

    X_source_train, y_source_train = X_source_full[train_idx], y_source_full[train_idx]
    X_source_test, y_source_test = X_source_full[test_idx], y_source_full[test_idx]

    np.random.seed(random_seed)
    perm_tgt = np.random.permutation(len(X_target_full))
    train_tgt_idx = perm_tgt[:int(0.7 * len(X_target_full))]
    test_tgt_idx = perm_tgt[int(0.7 * len(X_target_full)):]

    X_train_target, y_train_target = X_target_full[train_tgt_idx], y_target_full[train_tgt_idx]
    X_target_test, y_target_test = X_target_full[test_tgt_idx], y_target_full[test_tgt_idx]

    # Baseline Model for Degradation
    model_disde = LGBMRegressor(**lgb_params)
    model_disde.fit(X_source_train, y_source_train)

    reg_domain_classifier = LGBMClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.05,
        random_state=random_seed, class_weight='balanced',
        use_label_encoder=False, eval_metric='logloss'
    )

    print(f"\n>>> Running Degradation Decomposition ({source_name} -> {target_name})...")
    p2p, q2q, p2s, s2q = degradation_decomp_regression(
        X_source_full, y_source_full, X_target_full, y_target_full,
        model_disde, data_sum=min(20000, len(X_source_full), len(X_target_full)),
        K=8, domain_classifier=reg_domain_classifier, draw_calibration=False
    )

    print(f"Total Performance Degradation (p2p - q2q): {p2p - q2q:.4f}")
    print(f"Proportion of Y|X-shift:                  {(p2s - s2q) / (p2p - q2q):.4f}")
    print(f"Proportion of X-shift:                    {(p2p - p2s + s2q - q2q) / (p2p - q2q):.4f}")

    # Importance Sampling Reweighting
    wA, wB, new_X, new_weights = shared_reweight(X_source_train, X_train_target, K=8)

    # Train Reweighted Models
    source_model = LGBMRegressor(**lgb_params).fit(X_source_train, y_source_train, sample_weight=wA)
    target_model = LGBMRegressor(**lgb_params).fit(X_train_target, y_train_target, sample_weight=wB)

    pred_src, pred_tgt = source_model.predict(new_X), target_model.predict(new_X)
    new_Y = np.abs(pred_src - pred_tgt)

    print("\n>>> Model MAE Comparison:")
    print(
        f"[{source_name} Model] MAE on {source_name} (ID) Test: {mean_absolute_error(y_source_test, source_model.predict(X_source_test)):.4f}")
    print(
        f"[{source_name} Model] MAE on {target_name} (OOD) Test: {mean_absolute_error(y_target_test, source_model.predict(X_target_test)):.4f}")
    print(
        f"[{target_name} Model] MAE on {source_name} (ID) Test: {mean_absolute_error(y_source_test, target_model.predict(X_source_test)):.4f}")
    print(
        f"[{target_name} Model] MAE on {target_name} (OOD) Test: {mean_absolute_error(y_target_test, target_model.predict(X_target_test)):.4f}")

    # Risk Region Tree
    region_tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=100, min_weight_fraction_leaf=0.05)
    region_tree.fit(new_X, new_Y, sample_weight=new_weights)

    plt.figure(figsize=(25, 12))
    plot_tree(region_tree, filled=True, feature_names=feature_names, fontsize=10)
    plt.title(f"Risk Regions (Prediction Disagreement: {source_name} vs {target_name})")
    plt.savefig(plot_filename)
    plt.close()  # Free memory
    print(f"Saved region analysis plot to: {plot_filename}")


def extract_high_shift_rules(tree_model, feature_names, threshold_percentile=80):
    """
    Extracts rule paths from the decision tree leaves that exhibit
    the highest Y|X shift (prediction disagreement).
    """
    tree_ = tree_model.tree_
    if tree_.node_count == 1:
        # If the tree didn't split at all
        return [([], tree_.value[0][0][0], tree_.n_node_samples[0])]

    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    paths = []

    def recurse(node, path):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]

            # Left child (<= threshold)
            path.append(f"`{name}` <= {threshold:.4f}")
            recurse(tree_.children_left[node], path)
            path.pop()

            # Right child (> threshold)
            path.append(f"`{name}` > {threshold:.4f}")
            recurse(tree_.children_right[node], path)
            path.pop()
        else:
            # Reached a leaf node: Save (Rule, Shift Value, Number of Samples)
            paths.append((path[:], tree_.value[node][0][0], tree_.n_node_samples[node]))

    recurse(0, [])

    # Filter for the top X% of shift
    values = [p[1] for p in paths]
    threshold_val = np.percentile(values, threshold_percentile)

    high_shift_rules = [p for p in paths if p[1] >= threshold_val]
    # Sort from highest shift to lowest
    high_shift_rules.sort(key=lambda x: x[1], reverse=True)

    return high_shift_rules
