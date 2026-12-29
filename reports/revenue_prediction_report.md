# Revenue Prediction for Marketing Campaigns

## 1. Project Overview

Đề tài này mở rộng project Multi-Brand Marketing Campaign Performance Analysis sang Machine Learning để dự đoán Revenue của campaign. Pipeline ML được tách riêng và không thay đổi logic EDA / Business Analytics hiện tại.

## 2. ML Problem Definition

- Bài toán: Regression.
- Target: `Revenue`.
- Mục tiêu: dự đoán doanh thu campaign và so sánh hai bối cảnh dự đoán.

## 3. Dataset and Target

- Dataset: `data/processed/marketing_campaigns_features.csv`.
- Số dòng: **166,665**.
- Số cột: **36**.
- Target được train bằng `log1p(Revenue)` và đổi ngược bằng `expm1()` khi evaluate/predict.

## 4. Feature Sets

### Pre-campaign

Feature dùng trước khi campaign chạy:

```text
Brand, Campaign_Type, Target_Audience, Duration, Channel_Used, Language, Customer_Segment, Month, Quarter, Channel_Count, Is_Multi_Channel, Duration_Group, Month_Sin, Month_Cos, Brand_Campaign_Type, Brand_Customer_Segment, Channel_Campaign_Type
```

### After-funnel

Feature late-stage, chỉ dùng khi đã có funnel metrics:

```text
Brand, Campaign_Type, Target_Audience, Duration, Channel_Used, Language, Customer_Segment, Month, Quarter, Channel_Count, Is_Multi_Channel, Duration_Group, Month_Sin, Month_Cos, Brand_Campaign_Type, Brand_Customer_Segment, Channel_Campaign_Type, Impressions, Clicks, Leads, Conversions, CTR, Lead_Rate, Conversion_Rate, Acquisition_Cost, Total_Cost
```

## 5. Leakage Prevention

Các cột bị loại khỏi cả hai scenario:

```text
Revenue, ROI, Revenue_per_Conversion, Revenue_per_Click
```

Pre-campaign model không dùng Impressions, Clicks, Leads, Conversions, Acquisition_Cost (chi phí trên một conversion), Total_Cost hoặc KPI sinh từ funnel. After-funnel model phải được hiểu là late-stage prediction, không phải dự đoán trước campaign.

## 6. Train/Test Split Strategy

- Pre-campaign: **Temporal split với ranh giới ngày nghiêm ngặt tại 2025-04-04; train_date_max=2025-04-03 và test_date_min=2025-04-04.**
- After-funnel: **Temporal split với ranh giới ngày nghiêm ngặt tại 2025-04-04; train_date_max=2025-04-03 và test_date_min=2025-04-04.**
- Pipeline không cho cùng một ngày xuất hiện ở cả train và test khi temporal split.

## 7. Model Comparison

### Pre-campaign

| Model | MAE | RMSE | R2 | MAPE |
|---|---:|---:|---:|---:|
| dummy | 324,976.0217 | 505,861.0643 | -0.1261 | 116.5509% |
| ridge | 325,163.2282 | 505,142.3527 | -0.1229 | 117.5874% |
| random_forest | 325,206.9424 | 505,937.1308 | -0.1264 | 116.8022% |

### After-funnel

| Model | MAE | RMSE | R2 | MAPE |
|---|---:|---:|---:|---:|
| dummy | 324,976.0217 | 505,861.0643 | -0.1261 | 116.5509% |
| ridge | 165,383.2375 | 259,929.2185 | 0.7027 | 38.1309% |
| random_forest | 155,138.5014 | 233,819.7560 | 0.7594 | 35.5605% |

![Model Comparison RMSE](../results/plots/ml/35_model_comparison_rmse.png)

## 8. Best Model for Pre-campaign

- Best model: **ridge**.
- RMSE: **505,142.3527**.
- MAE: **325,163.2282**.
- R2: **-0.1229**.
- MAPE: **117.5874%**.

![Pre-campaign Actual vs Predicted](../results/plots/ml/31_actual_vs_predicted_pre_campaign.png)

![Pre-campaign Residual](../results/plots/ml/32_residual_distribution_pre_campaign.png)

## 9. Best Model for After-funnel

- Best model: **random_forest**.
- RMSE: **233,819.7560**.
- MAE: **155,138.5014**.
- R2: **0.7594**.
- MAPE: **35.5605%**.

![After-funnel Actual vs Predicted](../results/plots/ml/33_actual_vs_predicted_after_funnel.png)

![After-funnel Residual](../results/plots/ml/34_residual_distribution_after_funnel.png)

## 10. Interpretation

Pre-campaign model chỉ dùng thông tin biết trước, với R2 = **-0.1229**. R2 gần 0 hoặc âm nghĩa là các thuộc tính này không dự đoán được Revenue, không nên dùng model để lập ngân sách. Muốn cải thiện cần dữ liệu biết trước khác, ví dụ ngân sách dự kiến. After-funnel model thường có nhiều tín hiệu hơn vì đã biết funnel metrics, nên cần diễn giải là dự đoán late-stage.

## 11. Limitations

- Kết quả phụ thuộc vào dữ liệu lịch sử và không chứng minh quan hệ nhân quả.
- Pre-campaign model không thấy hành vi thực tế sau launch nên độ chính xác thường thấp hơn.
- After-funnel model không nên dùng cho quyết định ngân sách trước campaign.
- Nếu dataset thay đổi schema, cần kiểm tra lại feature set và leakage rules.

## 12. How to Use in Streamlit Dashboard

Train model trước:

```bash
venv/bin/python src/train_revenue_prediction.py
```

Chạy dashboard:

```bash
venv/bin/python -m streamlit run app/streamlit_app.py
```

Mở tab **Revenue Prediction ML**, chọn scenario, nhập feature và bấm Predict Revenue.
