"""Lập mốc Expected Revenue trước chiến dịch và đo Revenue Lift."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils.revenue_prediction import (
    CAC_COT_CAM,
    FEATURE_PRE_CAMPAIGN,
    TARGET,
    du_doan_ky_vong_oof,
    du_doan_revenue,
    ghi_json,
    kiem_tra_cot_bat_buoc,
    kiem_tra_data_leakage,
    luu_model,
    tach_feature_theo_kieu,
    tach_theo_thoi_gian,
    tai_du_lieu_revenue,
    tao_model_candidates,
    tao_pipeline,
    tinh_metrics,
)

DUONG_DAN_DU_LIEU = Path("data/processed/marketing_campaigns_features.csv")
DUONG_DAN_KY_VONG = Path("data/processed/revenue_expected.csv")
THU_MUC_MODEL = Path("models/revenue_prediction")
THU_MUC_BIEU_DO = Path("results/plots/ml")
DUONG_DAN_SUMMARY = Path("results/metrics/revenue_prediction_summary.json")
DUONG_DAN_REPORT = Path("reports/revenue_prediction_report.md")
DUONG_DAN_NOTEBOOK = Path("notebooks/03_revenue_prediction.ipynb")

COT_TOP = [
    "Campaign_ID",
    "Date",
    "Brand",
    "Channel_Used",
    "Campaign_Type",
    "Revenue",
    "Expected_Revenue",
    "Revenue_Lift_Pct",
    "Expected_Revenue_Group",
    "Revenue_Lift_Pct_Group",
]

# (giả định, điểm hợp, điểm không hợp)
GIAI_THICH_MODEL = {
    "dummy_mean": (
        "Mọi campaign có cùng kỳ vọng bằng doanh thu trung bình.",
        "Là mốc sàn: thuật toán nào không hơn nó thì feature không mang thông tin.",
        "Không phân biệt được campaign nào với campaign nào.",
    ),
    "ridge_log": (
        "Quan hệ tuyến tính trên log(Revenue).",
        "Đơn giản, chịu được Revenue lệch phải.",
        "Đổi ngược từ log cho ra trung bình nhân, thấp hơn trung bình thật, nên Lift bị đẩy lên.",
    ),
    "gamma_glm": (
        "Revenue dương, phương sai tăng theo giá trị; liên kết log.",
        "Dự đoán đúng trung bình Revenue, hệ số đọc được theo phần trăm.",
        "Chỉ bắt được hiệu ứng nhân đơn giản; không tạo ra tín hiệu khi feature không có.",
    ),
    "random_forest": (
        "Không giả định dạng quan hệ.",
        "Tự tìm tương tác giữa các thuộc tính.",
        "Dễ học nhiễu khi tín hiệu yếu; khó giải thích; file model lớn hơn.",
    ),
    "hist_gb_gamma": (
        "Cộng dồn nhiều cây nhỏ, hàm mất mát Gamma.",
        "Hợp target dương lệch phải và bắt được tương tác.",
        "Cần tinh chỉnh; với tín hiệu yếu dễ kém hơn mốc trung bình.",
    ),
    "xgboost_gamma": (
        "Boosting với mục tiêu Gamma.",
        "Mạnh trên dữ liệu bảng khi có tín hiệu.",
        "Thêm thư viện phụ thuộc; không hơn gì nếu feature không có thông tin.",
    ),
}


def luu_bieu_do(ten_tep: str) -> str:
    THU_MUC_BIEU_DO.mkdir(parents=True, exist_ok=True)
    duong_dan = THU_MUC_BIEU_DO / ten_tep
    plt.tight_layout()
    plt.savefig(duong_dan, dpi=140, bbox_inches="tight")
    plt.close()
    return str(duong_dan)


def ve_bieu_do(
    bang_metrics: pd.DataFrame, y_test: np.ndarray, y_pred: np.ndarray, du_lieu: pd.DataFrame
) -> dict[str, str]:
    """Vẽ các biểu đồ của phần dự đoán."""
    plots: dict[str, str] = {}
    mau = np.random.default_rng(42).choice(len(y_test), min(10000, len(y_test)), replace=False)
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred[mau], y_test[mau], s=5, alpha=0.3)
    plt.xlabel("Expected Revenue")
    plt.ylabel("Actual Revenue")
    plt.title("Test set: Actual vs Expected Revenue")
    plots["31_actual_vs_predicted_pre_campaign"] = luu_bieu_do("31_actual_vs_predicted_pre_campaign.png")

    plt.figure(figsize=(9, 5))
    sns.histplot(y_test - y_pred, bins=60)
    plt.xlabel("Actual - Expected")
    plt.title("Test set: residual")
    plots["32_residual_distribution_pre_campaign"] = luu_bieu_do("32_residual_distribution_pre_campaign.png")

    plt.figure(figsize=(10, 5))
    sns.barplot(data=bang_metrics, x="model", y="rmse", hue="tap")
    plt.title("RMSE theo thuật toán (test và backtest)")
    plots["35_model_comparison_rmse"] = luu_bieu_do("35_model_comparison_rmse.png")

    plt.figure(figsize=(9, 5))
    sns.histplot(du_lieu["Revenue_Lift_Pct"].clip(upper=500), bins=80)
    plt.axvline(0, color="#dc2626", linestyle="--")
    plt.xlabel("Revenue Lift % (cắt tại 500)")
    plt.title("Phân phối Revenue Lift")
    plots["41_revenue_lift_distribution"] = luu_bieu_do("41_revenue_lift_distribution.png")
    return plots


def bang_md(cot: list[str], cac_dong: list[list[Any]]) -> str:
    dong = ["| " + " | ".join(cot) + " |", "|" + "---|" * len(cot)]
    dong += ["| " + " | ".join(str(x) for x in d) + " |" for d in cac_dong]
    return "\n".join(dong)


def bang_metrics_md(metrics: dict[str, dict[str, dict[str, float]]], tap: str) -> str:
    return bang_md(
        ["Model", "R2", "MAE", "RMSE", "MAPE"],
        [
            [ten, f"{m[tap]['r2']:.4f}", f"{m[tap]['mae']:,.0f}", f"{m[tap]['rmse']:,.0f}", f"{m[tap]['mape']:.1f}%"]
            for ten, m in metrics.items()
        ],
    )


def bang_top_md(cac_dong: list[dict[str, Any]]) -> str:
    return bang_md(
        ["Campaign_ID", "Brand", "Channel_Used", "Campaign_Type", "Revenue", "Expected", "Lift %", "Lift % (nhóm)"],
        [
            [d["Campaign_ID"], d["Brand"], d["Channel_Used"], d["Campaign_Type"], f"{d['Revenue']:,.0f}",
             f"{d['Expected_Revenue']:,.0f}", f"{d['Revenue_Lift_Pct']:,.1f}", f"{d['Revenue_Lift_Pct_Group']:,.1f}"]
            for d in cac_dong
        ],
    )


def tao_report(tom_tat: dict[str, Any]) -> None:
    """Báo cáo Markdown; nhận định được viết theo số đo."""
    metrics = tom_tat["metrics"]
    moc = metrics["dummy_mean"]["test"]["rmse"]
    chon = tom_tat["best_model"]
    giai_thich = []
    for ten, m in metrics.items():
        gia_dinh, hop, khong_hop = GIAI_THICH_MODEL[ten]
        chenh = (moc - m["test"]["rmse"]) / moc * 100
        giai_thich.append(
            f"### {ten}{' (được chọn)' if ten == chon else ''}\n\n"
            f"- Giả định: {gia_dinh}\n- Thích hợp: {hop}\n- Không thích hợp: {khong_hop}\n"
            f"- Đo được: RMSE test thấp hơn mốc trung bình **{chenh:.2f}%** "
            f"(số âm là kém hơn), R2 backtest **{m['backtest']['r2']:.4f}**."
        )
    r2 = metrics[chon]["backtest"]["r2"]
    ket_luan = (
        "Feature biết trước chiến dịch **gần như không giải thích được Revenue**. "
        "Expected Revenue vì vậy gần như giống nhau giữa các campaign, và Lift chủ yếu phản ánh "
        "doanh thu cao hay thấp. Không dùng Lift để kết luận campaign được vận hành tốt hay kém."
        if r2 < 0.05
        else "Model giải thích được một phần Revenue; vẫn cần đọc Lift cùng sai số của model."
    )
    cac_tap = bang_md(
        ["Tập", "Số dòng", "Từ ngày", "Đến ngày"],
        [[t, f"{v['rows']:,}", v["date_min"], v["date_max"]] for t, v in tom_tat["split"].items()],
    )
    thang = bang_md(
        ["Tháng", "Số campaign", "Actual", "Expected", "Lift %"],
        [[d["month"], f"{d['campaigns']:,}", f"{d['actual']:,.0f}", f"{d['expected']:,.0f}", f"{d['lift_pct']:.2f}"]
         for d in tom_tat["backtest_by_month"]],
    )
    lift = tom_tat["lift_stats"]
    noi_dung = f"""# Expected Revenue và Revenue Lift

## 1. Mục tiêu

Lập mốc doanh thu kỳ vọng chỉ từ thông tin biết **trước** chiến dịch, rồi so với doanh thu thực tế:

`Revenue_Lift_Pct = (Revenue - Expected_Revenue) / Expected_Revenue * 100`

## 2. Kết luận chính

- Thuật toán được chọn: **{chon}** (RMSE thấp nhất trên tập test).
- `dummy_mean` được chọn nghĩa là không thuật toán nào hơn việc đoán bằng doanh thu trung bình.
- {ket_luan}

## 3. Chia dữ liệu 5:3:2 theo thời gian

{cac_tap}

Model train trên tập train; tập test để chọn thuật toán; backtest chỉ để kiểm tra.

## 4. So sánh thuật toán

### Test

{bang_metrics_md(metrics, "test")}

### Backtest

{bang_metrics_md(metrics, "backtest")}

![So sánh RMSE](../results/plots/ml/35_model_comparison_rmse.png)

## 5. Vì sao thích hợp, vì sao không

{chr(10).join(x + chr(10) for x in giai_thich)}
## 6. Backtest theo tháng ({chon})

{thang}

## 7. Revenue Lift trên toàn bộ dữ liệu

Expected Revenue dự đoán Out-of-Fold 5 fold (fold chia ngẫu nhiên, không theo thời gian).
Cột "nhóm" là mốc trung bình theo Brand x Channel_Used x Campaign_Type.

- Lift trung vị: **{lift['median']:.1f}%**; campaign vượt kỳ vọng: **{lift['share_above']:.1%}**.
- R2 Out-of-Fold của model: **{lift['oof_r2_model']:.4f}**; của mốc nhóm: **{lift['oof_r2_group']:.4f}**.

![Phân phối Lift](../results/plots/ml/41_revenue_lift_distribution.png)

### Top 10 vượt kỳ vọng

{bang_top_md(tom_tat['top_outperformers'])}

### Top 10 dưới kỳ vọng

{bang_top_md(tom_tat['top_underperformers'])}

## 8. Giới hạn

- Lift là chênh lệch so với mốc dự đoán, không chứng minh nguyên nhân.
- Loại khỏi feature: {", ".join(CAC_COT_CAM)}.
"""
    DUONG_DAN_REPORT.write_text(noi_dung, encoding="utf-8")


def tao_notebook() -> None:
    def md(*dong: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": list(dong)}

    def code(*dong: str) -> dict[str, Any]:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": list(dong)}

    notebook = {
        "cells": [
            md("# Expected Revenue và Revenue Lift\n", "Pipeline: `src/train_revenue_prediction.py`."),
            code("import json\n", "import pandas as pd\n",
                 "tom_tat = json.load(open('../results/metrics/revenue_prediction_summary.json', encoding='utf-8'))\n",
                 "tom_tat['best_model'], tom_tat['split']"),
            md("## So sánh thuật toán"),
            code("pd.DataFrame({ten: m['test'] for ten, m in tom_tat['metrics'].items()}).T"),
            md("![RMSE](../results/plots/ml/35_model_comparison_rmse.png)"),
            md("## Top vượt và dưới kỳ vọng"),
            code("pd.DataFrame(tom_tat['top_outperformers'])"),
            code("pd.DataFrame(tom_tat['top_underperformers'])"),
            md("![Lift](../results/plots/ml/41_revenue_lift_distribution.png)"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    DUONG_DAN_NOTEBOOK.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8")


def chay_train_revenue_prediction() -> None:
    bo_phan_tich = argparse.ArgumentParser(description="Expected Revenue và Revenue Lift.")
    bo_phan_tich.add_argument("--duong-dan-input", "--input-csv", default=str(DUONG_DAN_DU_LIEU))
    tham_so = bo_phan_tich.parse_args()
    sns.set_theme(style="whitegrid")

    du_lieu = tai_du_lieu_revenue(tham_so.duong_dan_input).reset_index(drop=True)
    kiem_tra_data_leakage(FEATURE_PRE_CAMPAIGN)
    kiem_tra_cot_bat_buoc(du_lieu, FEATURE_PRE_CAMPAIGN)
    cac_tap = tach_theo_thoi_gian(du_lieu)

    metrics: dict[str, dict[str, dict[str, float]]] = {}
    cac_model = {}
    du_doan: dict[str, dict[str, np.ndarray]] = {}
    for ten in tao_model_candidates():
        model = tao_pipeline(du_lieu, ten).fit(cac_tap["train"][FEATURE_PRE_CAMPAIGN], cac_tap["train"][TARGET])
        cac_model[ten] = model
        du_doan[ten] = {t: du_doan_revenue(model, cac_tap[t][FEATURE_PRE_CAMPAIGN]) for t in ["test", "backtest"]}
        metrics[ten] = {t: tinh_metrics(cac_tap[t][TARGET].to_numpy(), du_doan[ten][t]) for t in ["test", "backtest"]}
        print(f"{ten}: R2 test={metrics[ten]['test']['r2']:.4f}, backtest={metrics[ten]['backtest']['r2']:.4f}")
    chon = min(metrics, key=lambda ten: metrics[ten]["test"]["rmse"])

    backtest = cac_tap["backtest"].assign(Expected=du_doan[chon]["backtest"])
    theo_thang = backtest.groupby(backtest["Date"].dt.strftime("%Y-%m")).agg(
        campaigns=(TARGET, "size"), actual=(TARGET, "sum"), expected=("Expected", "sum")
    )
    theo_thang["lift_pct"] = (theo_thang["actual"] / theo_thang["expected"] - 1) * 100

    ky_vong_model, ky_vong_nhom = du_doan_ky_vong_oof(du_lieu, chon)
    for cot_ky_vong, cot_lift, gia_tri in [
        ("Expected_Revenue", "Revenue_Lift_Pct", ky_vong_model),
        ("Expected_Revenue_Group", "Revenue_Lift_Pct_Group", ky_vong_nhom),
    ]:
        du_lieu[cot_ky_vong] = gia_tri
        du_lieu[cot_lift] = (du_lieu[TARGET] - gia_tri) / gia_tri * 100

    bang_top = du_lieu[COT_TOP].assign(Date=du_lieu["Date"].dt.strftime("%Y-%m-%d"))
    DUONG_DAN_KY_VONG.parent.mkdir(parents=True, exist_ok=True)
    bang_top.to_csv(DUONG_DAN_KY_VONG, index=False)

    bang_metrics = pd.DataFrame(
        [{"model": ten, "tap": t, **m[t]} for ten, m in metrics.items() for t in m]
    )
    plots = ve_bieu_do(bang_metrics, cac_tap["test"][TARGET].to_numpy(), du_doan[chon]["test"], du_lieu)

    tom_tat = {
        "project_name": "Expected Revenue và Revenue Lift",
        "rows": int(len(du_lieu)),
        "split": {
            t: {"rows": int(len(v)), "date_min": str(v["Date"].min().date()), "date_max": str(v["Date"].max().date())}
            for t, v in cac_tap.items()
        },
        "features": FEATURE_PRE_CAMPAIGN,
        "best_model": chon,
        "metrics": metrics,
        "backtest_by_month": [{"month": k, **v} for k, v in theo_thang.to_dict("index").items()],
        "lift_stats": {
            "median": float(du_lieu["Revenue_Lift_Pct"].median()),
            "mean": float(du_lieu["Revenue_Lift_Pct"].mean()),
            "share_above": float((du_lieu["Revenue_Lift_Pct"] > 0).mean()),
            "oof_r2_model": tinh_metrics(du_lieu[TARGET], ky_vong_model)["r2"],
            "oof_r2_group": tinh_metrics(du_lieu[TARGET], ky_vong_nhom)["r2"],
        },
        "top_outperformers": bang_top.nlargest(10, "Revenue_Lift_Pct").to_dict("records"),
        "top_underperformers": bang_top.nsmallest(10, "Revenue_Lift_Pct").to_dict("records"),
        "plots": plots,
    }
    categorical, numeric = tach_feature_theo_kieu(du_lieu, FEATURE_PRE_CAMPAIGN)
    luu_model(cac_model[chon], THU_MUC_MODEL / "pre_campaign_model.joblib")
    ghi_json(
        {
            "model_file": "pre_campaign_model.joblib",
            "best_model": chon,
            "features": FEATURE_PRE_CAMPAIGN,
            "categorical_features": categorical,
            "numeric_features": numeric,
            "test_metrics": metrics[chon]["test"],
            "backtest_metrics": metrics[chon]["backtest"],
        },
        THU_MUC_MODEL / "model_metadata.json",
    )
    ghi_json(tom_tat, DUONG_DAN_SUMMARY)
    tao_report(tom_tat)
    tao_notebook()
    print(f"Thuật toán được chọn: {chon}")
    print(f"Đã lưu: {DUONG_DAN_SUMMARY}, {DUONG_DAN_REPORT}, {DUONG_DAN_KY_VONG}")


if __name__ == "__main__":
    chay_train_revenue_prediction()
