import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
import scipy.sparse as sp

# ── Optional heavy boosters ──────────────────────────────────────────────────
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ── Config ───────────────────────────────────────────────────────────────────
RANDOM_STATE  = 42
N_SPLITS      = 10
N_SEEDS       = 5
PSEUDO_THRESH = 0.92      # confidence threshold for pseudo-labelling
PSEUDO_ROUNDS = 2         # pseudo-label iterations
TEXT_SVD_DIM  = 40        # LSA dims per text column
DATA_DIR      = Path(".")

np.random.seed(RANDOM_STATE)


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════
def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    return train, test


# ═══════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════
ATT_COLS = [f"Att_Subject_{i:02d}" for i in range(1, 41)]

def _clean_att(df):
    """Replace sentinel -1 / outlier attendance values."""
    att = df[ATT_COLS].copy()
    # -1 means subject not taken → NaN
    att.replace(-1, np.nan, inplace=True)
    # Values > 20 are likely data entry errors (99, 100) → NaN
    att[att > 20] = np.nan
    # Negative besides -1 → NaN
    att[att < 0] = np.nan
    return att

def _english_rank(level):
    order = {
        "A1": 1, "A2": 2, "B1": 3, "B2": 4, "B2.": 4,
        "C1": 5, "C2": 6,
        "IELTS 4.5": 4, "IELTS 5.0": 4, "IELTS 5.5": 5,
        "IELTS 6.0": 5, "IELTS 6.0+": 6, "IELTS 6.5": 6,
        "IELTS 7.0": 7, "IELTS 7.0+": 7,
        "TOEIC 450": 3, "TOEIC 500": 3, "TOEIC 600": 4,
        "TOEIC 700": 5, "TOEIC 800": 6,
    }
    return order.get(str(level).strip(), 0)

def build_tabular_features(df):
    att = _clean_att(df)

    feats = pd.DataFrame(index=df.index)

    # ── Attendance aggregates ──────────────────────────────────────────────
    feats["att_mean"]           = att.mean(axis=1)
    feats["att_std"]            = att.std(axis=1)
    feats["att_min"]            = att.min(axis=1)
    feats["att_max"]            = att.max(axis=1)
    feats["att_median"]         = att.median(axis=1)
    feats["att_q25"]            = att.quantile(0.25, axis=1)
    feats["att_q75"]            = att.quantile(0.75, axis=1)
    feats["att_iqr"]            = feats["att_q75"] - feats["att_q25"]
    feats["att_count_valid"]    = att.notna().sum(axis=1)
    feats["att_count_low"]      = (att < 8).sum(axis=1)    # likely failed
    feats["att_count_mid"]      = ((att >= 8) & (att < 12)).sum(axis=1)
    feats["att_count_high"]     = (att >= 12).sum(axis=1)
    feats["att_count_zero"]     = (att == 0).sum(axis=1)
    feats["att_pct_low"]        = feats["att_count_low"] / (feats["att_count_valid"] + 1e-6)
    feats["att_pct_high"]       = feats["att_count_high"] / (feats["att_count_valid"] + 1e-6)
    feats["att_fail_rate"]      = (att < 5).sum(axis=1) / (feats["att_count_valid"] + 1e-6)
    feats["att_sum"]            = att.sum(axis=1)
    feats["att_skew"]           = att.skew(axis=1)
    feats["att_kurt"]           = att.kurt(axis=1)
    feats["att_range"]          = feats["att_max"] - feats["att_min"]
    feats["att_cv"]             = feats["att_std"] / (feats["att_mean"] + 1e-6)

    # Trend: later subjects minus earlier subjects
    early = att[ATT_COLS[:10]].mean(axis=1)
    late  = att[ATT_COLS[-10:]].mean(axis=1)
    feats["att_trend"]          = late - early

    # Consecutive subjects taken (run length)
    def max_consecutive(row):
        valid = (~row.isna()).astype(int).values
        max_run = run = 0
        for v in valid:
            run = run + 1 if v else 0
            max_run = max(max_run, run)
        return max_run
    feats["att_max_consec"]     = att.apply(max_consecutive, axis=1)

    # ── Core numeric ──────────────────────────────────────────────────────
    feats["training_score"]     = df["Training_Score_Mixed"].fillna(df["Training_Score_Mixed"].median())
    feats["count_f"]            = df["Count_F"].fillna(0)
    feats["tuition_debt"]       = df["Tuition_Debt"].fillna(0)
    feats["has_debt"]           = (feats["tuition_debt"] > 0).astype(int)
    feats["age"]                = df["Age"]
    feats["english_rank"]       = df["English_Level"].apply(_english_rank)
    feats["club_member"]        = (df["Club_Member"].str.strip() == "Yes").astype(int)

    # Score × attendance interaction
    feats["score_x_att"]        = feats["training_score"] * feats["att_mean"]
    feats["countf_x_attlow"]    = feats["count_f"] * feats["att_pct_low"]
    feats["debt_x_countf"]      = feats["tuition_debt"] * feats["count_f"]

    # ── Address features ──────────────────────────────────────────────────
    feats["hometown_ha_noi"]    = df["Hometown"].str.contains("Hà Nội|Ha Noi", na=False).astype(int)
    feats["addr_ha_noi"]        = df["Current_Address"].str.contains("Hà Nội|Ha Noi", na=False).astype(int)
    feats["addr_dong_da"]       = df["Current_Address"].str.contains("Đống Đa", na=False).astype(int)
    feats["addr_thanh_xuan"]    = df["Current_Address"].str.contains("Thanh Xuân", na=False).astype(int)
    feats["same_city"]          = (feats["hometown_ha_noi"] == feats["addr_ha_noi"]).astype(int)

    # Admission mode label encode
    adm_map = {m: i for i, m in enumerate(sorted(df["Admission_Mode"].dropna().unique()))}
    feats["admission_mode"]     = df["Admission_Mode"].map(adm_map).fillna(-1)

    # Gender
    feats["gender"]             = (df["Gender"].str.strip() == "Nam").astype(int)

    # Compound risk score
    feats["risk_score"] = (
        feats["count_f"] * 2 +
        feats["has_debt"] +
        feats["att_pct_low"] * 3 -
        feats["english_rank"] * 0.5 -
        feats["club_member"] * 0.3
    )

    return feats


def build_text_features(train_df, test_df, n_components=TEXT_SVD_DIM):
    """TF-IDF + SVD on Advisor_Notes and Personal_Essay."""
    all_dfs   = [train_df, test_df]
    n_train   = len(train_df)

    text_parts = []
    for col in ["Advisor_Notes", "Personal_Essay"]:
        corpus = pd.concat([train_df[col].fillna(""),
                            test_df[col].fillna("")], ignore_index=True)

        tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=8000,
            sublinear_tf=True,
            min_df=3,
        )
        tfidf_word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            min_df=3,
        )
        X_char = tfidf.fit_transform(corpus)
        X_word = tfidf_word.fit_transform(corpus)
        X_all  = sp.hstack([X_char, X_word])

        svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
        X_svd = svd.fit_transform(X_all)

        cols = [f"{col}_svd_{i}" for i in range(n_components)]
        df_svd = pd.DataFrame(X_svd, columns=cols)
        text_parts.append(df_svd)

    text_feats = pd.concat(text_parts, axis=1)
    text_train = text_feats.iloc[:n_train].reset_index(drop=True)
    text_test  = text_feats.iloc[n_train:].reset_index(drop=True)

    # Extra hand-crafted text signals
    def text_signals(df, col):
        s = df[col].fillna("")
        return pd.DataFrame({
            f"{col}_len":       s.str.len(),
            f"{col}_word_cnt":  s.str.split().str.len(),
            f"{col}_pct_upper": s.apply(lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)),
            f"{col}_has_neg":   s.str.contains("không|bỏ|nghỉ|muộn|tụt|kém", case=False, na=False).astype(int),
            f"{col}_has_pos":   s.str.contains("tốt|chăm|giỏi|xuất|đúng giờ|nổi bật", case=False, na=False).astype(int),
        })

    for df_part, src_df in [(text_train, train_df), (text_test, test_df)]:
        for col in ["Advisor_Notes", "Personal_Essay"]:
            sig = text_signals(src_df, col).reset_index(drop=True)
            for c in sig.columns:
                df_part[c] = sig[c].values

    return text_train, text_test


def prepare_features(train_df, test_df):
    tab_train = build_tabular_features(train_df).reset_index(drop=True)
    tab_test  = build_tabular_features(test_df).reset_index(drop=True)
    txt_train, txt_test = build_text_features(train_df, test_df)

    X_train = pd.concat([tab_train, txt_train], axis=1).astype(np.float32)
    X_test  = pd.concat([tab_test,  txt_test],  axis=1).astype(np.float32)

    # Replace infinities
    X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

    return X_train, X_test


# ═══════════════════════════════════════════════════════════════════════════
# 3. MODEL ZOO
# ═══════════════════════════════════════════════════════════════════════════
def get_base_models(seed):
    models = {}

    models["hgb"] = HistGradientBoostingClassifier(
        max_iter=800,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=2.0,
        learning_rate=0.04,
        max_leaf_nodes=31,
        early_stopping=False,
        class_weight="balanced",
        random_state=seed,
    )

    models["hgb_deep"] = HistGradientBoostingClassifier(
        max_iter=600,
        max_depth=8,
        min_samples_leaf=15,
        l2_regularization=1.5,
        learning_rate=0.05,
        max_leaf_nodes=63,
        early_stopping=False,
        class_weight="balanced",
        random_state=seed + 1,
    )

    models["et"] = ExtraTreesClassifier(
        n_estimators=800,
        max_depth=None,
        min_samples_leaf=3,
        max_features=0.5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )

    models["rf"] = RandomForestClassifier(
        n_estimators=600,
        max_depth=20,
        min_samples_leaf=4,
        max_features=0.4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )

    if HAS_CATBOOST:
        models["cat"] = CatBoostClassifier(
            iterations=800,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=5,
            border_count=128,
            loss_function="MultiClass",
            eval_metric="TotalF1:average=Macro",
            class_weights=[1.0, 2.87, 4.80],
            random_seed=seed,
            verbose=0,
        )

    if HAS_LGB:
        models["lgb"] = lgb.LGBMClassifier(
            n_estimators=800,
            num_leaves=31,
            max_depth=6,
            learning_rate=0.05,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )

    if HAS_XGB:
        models["xgb"] = xgb.XGBClassifier(
            n_estimators=800,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            use_label_encoder=False,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=seed,
        )

    return models


def get_meta_model():
    return LogisticRegression(
        C=0.3,
        max_iter=2000,
        solver="lbfgs",
        multi_class="multinomial",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 4. CROSS-VALIDATED OOF + STACKING
# ═══════════════════════════════════════════════════════════════════════════
def run_cv_seed(X, y, X_test, seed, n_splits=N_SPLITS):
    """
    Returns:
        oof_proba  : (n_train, n_models * n_classes)
        test_proba : (n_test,  n_models * n_classes)   averaged over folds
        f1_scores  : per-fold f1
    """
    models     = get_base_models(seed)
    n_classes  = 3
    n_models   = len(models)
    n_train    = len(X)
    n_test     = len(X_test)

    oof_proba  = np.zeros((n_train, n_models * n_classes), dtype=np.float32)
    test_proba = np.zeros((n_test,  n_models * n_classes), dtype=np.float32)
    f1_scores  = []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    imputer = SimpleImputer(strategy="median")
    X_np    = imputer.fit_transform(X)
    Xt_np   = imputer.transform(X_test)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_np, y)):
        X_tr, X_va = X_np[tr_idx], X_np[va_idx]
        y_tr, y_va = y[tr_idx],    y[va_idx]

        fold_oof   = np.zeros((len(va_idx), n_models * n_classes), dtype=np.float32)
        fold_test  = np.zeros((n_test,       n_models * n_classes), dtype=np.float32)

        for m_idx, (mname, model) in enumerate(models.items()):
            sl = slice(m_idx * n_classes, (m_idx + 1) * n_classes)
            model.fit(X_tr, y_tr)
            fold_oof[:, sl]  = model.predict_proba(X_va)
            fold_test[:, sl] = model.predict_proba(Xt_np)

        # Fold OOF prediction (average model probas for F1 calc)
        avg_oof = fold_oof.reshape(-1, n_models, n_classes).mean(axis=1)
        y_pred  = np.argmax(avg_oof, axis=1)
        fold_f1 = f1_score(y_va, y_pred, average="macro")
        f1_scores.append(fold_f1)

        oof_proba[va_idx]  = fold_oof
        test_proba        += fold_test / n_splits

        print(f"  Seed {seed} | Fold {fold+1}/{n_splits} | F1={fold_f1:.5f}")

    return oof_proba, test_proba, f1_scores


# ═══════════════════════════════════════════════════════════════════════════
# 5. PSEUDO-LABELLING
# ═══════════════════════════════════════════════════════════════════════════
def pseudo_label_round(X_train, y_train, X_test, test_proba_avg, threshold=PSEUDO_THRESH):
    """Add high-confidence test predictions to training set."""
    max_conf = test_proba_avg.max(axis=1)
    pseudo_mask  = max_conf >= threshold
    pseudo_labels = test_proba_avg.argmax(axis=1)

    n_pseudo = pseudo_mask.sum()
    if n_pseudo == 0:
        return X_train, y_train, 0

    X_pseudo = X_test.values[pseudo_mask]
    y_pseudo = pseudo_labels[pseudo_mask]

    X_aug = np.vstack([X_train, X_pseudo])
    y_aug = np.concatenate([y_train, y_pseudo])
    return X_aug, y_aug, n_pseudo


# ═══════════════════════════════════════════════════════════════════════════
# 6. META-LEARNER (Level-2 stacking)
# ═══════════════════════════════════════════════════════════════════════════
def train_meta(oof_all, y_train, test_all):
    """
    oof_all  : (n_train, n_seeds * n_models * n_classes)
    test_all : (n_test,  ...)
    """
    scaler  = StandardScaler()
    oof_sc  = scaler.fit_transform(oof_all)
    test_sc = scaler.transform(test_all)

    meta = get_meta_model()
    meta.fit(oof_sc, y_train)
    meta_pred  = meta.predict(test_sc)
    meta_proba = meta.predict_proba(test_sc)
    meta_oof   = meta.predict(oof_sc)

    cv_f1 = f1_score(y_train, meta_oof, average="macro")
    return meta_pred, meta_proba, cv_f1


# ═══════════════════════════════════════════════════════════════════════════
# 7. MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("Loading data ...")
    train_df, test_df = load_data()

    y_train   = train_df["Academic_Status"].values
    test_ids  = test_df["Student_ID"].values

    print("Engineering features ...")
    X_train, X_test = prepare_features(train_df, test_df)
    print(f"  Feature matrix: train={X_train.shape}, test={X_test.shape}")

    # ── Seed-blended CV ─────────────────────────────────────────────────
    seeds       = [RANDOM_STATE + i * 13 for i in range(N_SEEDS)]
    oof_parts   = []
    test_parts  = []
    all_f1      = []

    for seed in seeds:
        print(f"\n▶ Running seed={seed} ...")
        imputer = SimpleImputer(strategy="median")
        X_tr_np = imputer.fit_transform(X_train)
        X_te_np = imputer.transform(X_test)

        oof_p, tst_p, f1s = run_cv_seed(
            pd.DataFrame(X_tr_np), y_train,
            pd.DataFrame(X_te_np), seed
        )
        oof_parts.append(oof_p)
        test_parts.append(tst_p)
        all_f1.extend(f1s)

    oof_all  = np.hstack(oof_parts)    # (n_train, seeds * models * classes)
    test_all = np.hstack(test_parts)   # (n_test,  ...)

    # Average test probas for pseudo-labelling
    n_classes = 3
    test_proba_avg = test_all.reshape(len(X_test), -1, n_classes).mean(axis=1)

    # ── Pseudo-labelling ────────────────────────────────────────────────
    imputer_pl = SimpleImputer(strategy="median")
    X_tr_np_pl = imputer_pl.fit_transform(X_train)
    X_te_np_pl = imputer_pl.transform(X_test)

    X_aug, y_aug = X_tr_np_pl, y_train
    for pl_round in range(PSEUDO_ROUNDS):
        X_aug, y_aug, n_added = pseudo_label_round(
            X_aug, y_aug,
            pd.DataFrame(X_te_np_pl),
            test_proba_avg,
            threshold=PSEUDO_THRESH - pl_round * 0.04,
        )
        print(f"\n▶ Pseudo-label round {pl_round+1}: added {n_added} samples "
              f"(total train={len(y_aug)})")

    # Re-run one seed on augmented data for final test proba
    if len(y_aug) > len(y_train):
        print("\n▶ Re-training on pseudo-labelled data ...")
        oof_pl, test_pl, f1s_pl = run_cv_seed(
            pd.DataFrame(X_aug[:len(y_train)]), y_train,
            pd.DataFrame(X_te_np_pl), RANDOM_STATE + 999
        )
        # Blend pl test proba with original
        test_pl_avg = test_pl.reshape(len(X_test), -1, n_classes).mean(axis=1)
        test_proba_avg = 0.6 * test_proba_avg + 0.4 * test_pl_avg
        oof_all  = np.hstack([oof_all,  oof_pl])
        test_all = np.hstack([test_all, test_pl])

    # ── Level-2 Meta-Learner ─────────────────────────────────────────────
    print("\n▶ Training meta-learner ...")
    meta_pred, meta_proba, meta_cv_f1 = train_meta(oof_all, y_train, test_all)
    print(f"  Meta-learner OOF Macro F1: {meta_cv_f1:.5f}")

    # ── Blend meta + direct average ─────────────────────────────────────
    direct_pred = np.argmax(test_proba_avg, axis=1)
    meta_proba_norm = meta_proba / meta_proba.sum(axis=1, keepdims=True)
    blend_proba = 0.55 * meta_proba_norm + 0.45 * test_proba_avg
    final_pred  = np.argmax(blend_proba, axis=1)

    # ── CV Summary ──────────────────────────────────────────────────────
    base_cv_f1 = np.mean(all_f1)
    print(f"\n{'='*60}")
    print(f"  Base CV Macro F1 (mean over folds×seeds): {base_cv_f1:.5f}")
    print(f"  Meta OOF Macro F1: {meta_cv_f1:.5f}")
    print(f"  Fold F1 std: {np.std(all_f1):.5f}")
    print(f"{'='*60}")

    # ── Submission ──────────────────────────────────────────────────────
    submission = pd.DataFrame({
        "Student_ID":      test_ids,
        "Academic_Status": final_pred,
    })
    submission.to_csv("submission.csv", index=False)
    print(f"\nSubmission saved → submission.csv ({len(submission)} rows)")
    print("Class distribution in submission:")
    print(submission["Academic_Status"].value_counts().sort_index())


if __name__ == "__main__":
    main()