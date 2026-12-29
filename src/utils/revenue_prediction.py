"""Tien ich train va du doan Revenue cho campaign marketing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - phụ thuộc môi trường cài đặt
    XGBRegressor = None

RANDOM_STATE = 42
TARGET = "Revenue"

FEATURE_PRE_CAMPAIGN = [
    "Brand",
    "Campaign_Type",
    "Target_Audience",
    "Duration",
    "Channel_Used",
    "Language",
    "Customer_Segment",
    "Month",
    "Quarter",
    "Channel_Count",
    "Is_Multi_Channel",
    "Duration_Group",
    "Month_Sin",
    "Month_Cos",
    "Brand_Campaign_Type",
    "Brand_Customer_Segment",
    "Channel_Campaign_Type",
]

# Chỉ biết sau khi campaign chạy, không được làm feature
CAC_COT_CAM = [
    "Revenue",
    "ROI",
    "Revenue_per_Conversion",
    "Revenue_per_Click",
    "Impressions",
    "Clicks",
    "Leads",
    "Conversions",
    "CTR",
    "Lead_Rate",
    "Conversion_Rate",
    "Acquisition_Cost",
    "Total_Cost",
    "Engagement_Score",
]

# Tỷ lệ train / test / backtest, chia theo thời gian
TI_LE_CHIA = (0.5, 0.3, 0.2)
CAC_COT_NHOM = ["Brand", "Channel_Used", "Campaign_Type"]


def chia_an_toan(tu_so: pd.Series, mau_so: pd.Series) -> pd.Series:
    """Chia an toàn và trả 0 khi mẫu số bằng 0."""
    ket_qua = tu_so.div(mau_so.where(mau_so != 0))
    return ket_qua.replace([np.inf, -np.inf], np.nan).fillna(0)


def tao_nhom_theo_phan_vi(du_lieu: pd.DataFrame, cot: str, cot_moi: str) -> None:
    """Tạo nhóm Low/Medium/High theo phân vị, fallback khi dữ liệu ít biến động."""
    try:
        du_lieu[cot_moi] = pd.qcut(
            du_lieu[cot],
            q=3,
            labels=["Low", "Medium", "High"],
            duplicates="drop",
        ).astype("string")
    except ValueError:
        du_lieu[cot_moi] = "Medium"
    du_lieu[cot_moi] = du_lieu[cot_moi].fillna("Unknown")


def tao_feature_revenue_prediction(du_lieu: pd.DataFrame) -> pd.DataFrame:
    """Tạo feature phục vụ Revenue Prediction, ưu tiên feature không gây leakage."""
    du_lieu = du_lieu.copy()

    if "Date" in du_lieu.columns:
        du_lieu["Date"] = pd.to_datetime(du_lieu["Date"], errors="coerce")
        if "Month" not in du_lieu.columns:
            du_lieu["Month"] = du_lieu["Date"].dt.month
        if "Quarter" not in du_lieu.columns:
            du_lieu["Quarter"] = du_lieu["Date"].dt.quarter

    if "Month" in du_lieu.columns:
        thang = pd.to_numeric(du_lieu["Month"], errors="coerce").fillna(1)
        du_lieu["Month_Sin"] = np.sin(2 * np.pi * thang / 12)
        du_lieu["Month_Cos"] = np.cos(2 * np.pi * thang / 12)

    if "Channel_Used" in du_lieu.columns:
        chuoi_kenh = du_lieu["Channel_Used"].fillna("").astype(str)
        du_lieu["Channel_Count"] = chuoi_kenh.apply(
            lambda gia_tri: len([kenh for kenh in gia_tri.split(",") if kenh.strip()])
        )
        du_lieu["Is_Multi_Channel"] = (du_lieu["Channel_Count"] > 1).astype(int)

    if "Duration" in du_lieu.columns:
        tao_nhom_theo_phan_vi(du_lieu, "Duration", "Duration_Group")

    for cot_moi, cot_trai, cot_phai in [
        ("Brand_Campaign_Type", "Brand", "Campaign_Type"),
        ("Brand_Customer_Segment", "Brand", "Customer_Segment"),
        ("Channel_Campaign_Type", "Channel_Used", "Campaign_Type"),
    ]:
        if {cot_trai, cot_phai}.issubset(du_lieu.columns):
            du_lieu[cot_moi] = (
                du_lieu[cot_trai].fillna("Unknown").astype(str)
                + " | "
                + du_lieu[cot_phai].fillna("Unknown").astype(str)
            )

    if "Conversion_Rate" not in du_lieu.columns and {"Conversions", "Leads"}.issubset(du_lieu.columns):
        du_lieu["Conversion_Rate"] = chia_an_toan(du_lieu["Conversions"], du_lieu["Leads"])
    if "Total_Cost" not in du_lieu.columns and {"Acquisition_Cost", "Conversions"}.issubset(du_lieu.columns):
        du_lieu["Total_Cost"] = du_lieu["Acquisition_Cost"] * du_lieu["Conversions"]

    return du_lieu


def tai_du_lieu_revenue(duong_dan_csv: str | Path) -> pd.DataFrame:
    """Tải dữ liệu feature và bổ sung alias nội bộ nếu dataset dùng tên KPI khác."""
    duong_dan_csv = Path(duong_dan_csv)
    if not duong_dan_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu ML: {duong_dan_csv}")

    du_lieu = pd.read_csv(duong_dan_csv)
    if "Date" in du_lieu.columns:
        du_lieu["Date"] = pd.to_datetime(du_lieu["Date"], errors="coerce")

    return tao_feature_revenue_prediction(du_lieu)


def kiem_tra_cot_bat_buoc(du_lieu: pd.DataFrame, feature_columns: list[str]) -> None:
    """Báo lỗi rõ ràng nếu thiếu target hoặc feature cần dùng."""
    cac_cot_thieu = sorted(set([TARGET] + feature_columns) - set(du_lieu.columns))
    if cac_cot_thieu:
        raise ValueError(
            "Dữ liệu thiếu cột cho Revenue Prediction: " + ", ".join(cac_cot_thieu)
        )


def kiem_tra_data_leakage(feature_columns: list[str]) -> None:
    """Chặn feature chỉ biết sau campaign hoặc tính từ Revenue."""
    cac_cot_loi = sorted(
        cot for cot in feature_columns if cot in CAC_COT_CAM or "revenue" in cot.lower()
    )
    if cac_cot_loi:
        raise ValueError("Phát hiện data leakage: " + ", ".join(cac_cot_loi))


def tach_feature_theo_kieu(
    du_lieu: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[str], list[str]]:
    """Tách feature phân loại và feature số."""
    numeric_features = [
        cot for cot in feature_columns if is_numeric_dtype(du_lieu[cot])
    ]
    categorical_features = [cot for cot in feature_columns if cot not in numeric_features]
    return categorical_features, numeric_features


def tao_one_hot_encoder() -> OneHotEncoder:
    """Tạo OneHotEncoder tương thích nhiều phiên bản sklearn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - chỉ dùng cho sklearn cũ
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def tao_preprocessor(
    categorical_features: list[str],
    numeric_features: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """Tạo ColumnTransformer cho categorical và numeric features."""
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", tao_one_hot_encoder()),
        ]
    )
    numeric_pipeline = Pipeline(steps=numeric_steps)

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, categorical_features),
            ("num", numeric_pipeline, numeric_features),
        ],
        remainder="drop",
    )


def tao_model_candidates(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Các thuật toán so sánh; mọi model đều trả thẳng Revenue."""
    models: dict[str, Any] = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge_log": TransformedTargetRegressor(
            regressor=Ridge(alpha=1.0), func=np.log1p, inverse_func=np.expm1
        ),
        "gamma_glm": GammaRegressor(alpha=0.01, max_iter=1000),
        "random_forest": RandomForestRegressor(
            n_estimators=80,
            max_depth=8,
            min_samples_leaf=50,
            n_jobs=-1,
            random_state=random_state,
        ),
        "hist_gb_gamma": HistGradientBoostingRegressor(
            loss="gamma",
            max_depth=4,
            learning_rate=0.05,
            max_iter=200,
            random_state=random_state,
        ),
    }
    if XGBRegressor is not None:
        models["xgboost_gamma"] = XGBRegressor(
            objective="reg:gamma",
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            random_state=random_state,
            n_jobs=-1,
        )
    return models


def tao_pipeline(du_lieu: pd.DataFrame, ten_model: str) -> Pipeline:
    """Ghép tiền xử lý với một thuật toán."""
    categorical_features, numeric_features = tach_feature_theo_kieu(du_lieu, FEATURE_PRE_CAMPAIGN)
    return Pipeline(
        steps=[
            (
                "preprocessor",
                tao_preprocessor(
                    categorical_features,
                    numeric_features,
                    scale_numeric=ten_model in {"ridge_log", "gamma_glm"},
                ),
            ),
            ("model", tao_model_candidates()[ten_model]),
        ]
    )


def tach_theo_thoi_gian(du_lieu: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chia train/test/backtest theo TI_LE_CHIA; một ngày chỉ nằm trong một tập."""
    du_lieu = du_lieu.dropna(subset=[TARGET, "Date"]).sort_values("Date")
    moc_1 = du_lieu["Date"].iloc[int(len(du_lieu) * TI_LE_CHIA[0])]
    moc_2 = du_lieu["Date"].iloc[int(len(du_lieu) * (TI_LE_CHIA[0] + TI_LE_CHIA[1]))]
    cac_tap = {
        "train": du_lieu[du_lieu["Date"] < moc_1],
        "test": du_lieu[(du_lieu["Date"] >= moc_1) & (du_lieu["Date"] < moc_2)],
        "backtest": du_lieu[du_lieu["Date"] >= moc_2],
    }
    if any(tap.empty for tap in cac_tap.values()):
        raise ValueError("Không đủ số ngày để chia train/test/backtest.")
    return cac_tap


def du_doan_ky_vong_oof(
    du_lieu: pd.DataFrame, ten_model: str, so_fold: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Expected Revenue Out-of-Fold: theo model và theo trung bình nhóm.

    Mỗi dòng được dự đoán bởi dữ liệu không chứa chính nó.
    """
    ky_vong_model = np.zeros(len(du_lieu))
    ky_vong_nhom = np.zeros(len(du_lieu))
    pipeline = tao_pipeline(du_lieu, ten_model)
    chia_fold = KFold(n_splits=so_fold, shuffle=True, random_state=RANDOM_STATE)
    for chi_so_train, chi_so_test in chia_fold.split(du_lieu):
        train, test = du_lieu.iloc[chi_so_train], du_lieu.iloc[chi_so_test]
        model = clone(pipeline).fit(train[FEATURE_PRE_CAMPAIGN], train[TARGET])
        ky_vong_model[chi_so_test] = du_doan_revenue(model, test[FEATURE_PRE_CAMPAIGN])
        trung_binh = train.groupby(CAC_COT_NHOM)[TARGET].mean().rename("ky_vong")
        ky_vong_nhom[chi_so_test] = (
            test[CAC_COT_NHOM]
            .join(trung_binh, on=CAC_COT_NHOM)["ky_vong"]
            .fillna(train[TARGET].mean())
            .to_numpy()
        )
    return ky_vong_model, ky_vong_nhom


def tinh_mape_an_toan(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tính MAPE, bỏ qua dòng target bằng 0 để tránh chia cho 0."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def tinh_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính metrics hồi quy trên thang Revenue gốc."""
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0)
    y_true = np.asarray(y_true, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": tinh_mape_an_toan(y_true, y_pred),
    }


def du_doan_revenue(model: Pipeline, du_lieu_feature: pd.DataFrame) -> np.ndarray:
    """Dự đoán Revenue (không âm)."""
    return np.maximum(model.predict(du_lieu_feature), 0)


def luu_model(model: Pipeline, duong_dan: str | Path) -> None:
    """Lưu model bằng joblib."""
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, duong_dan)


def ghi_json(du_lieu: dict[str, Any], duong_dan: str | Path) -> None:
    """Ghi JSON có định dạng."""
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duong_dan.write_text(json.dumps(du_lieu, indent=2, ensure_ascii=False), encoding="utf-8")
