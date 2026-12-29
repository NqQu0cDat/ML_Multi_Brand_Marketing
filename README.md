# Multi-Brand Marketing Campaign Performance Analysis

Phân tích hiệu quả chiến dịch marketing của Nykaa, Purplle và Tira nhằm đánh giá KPI, tìm business insight, dự đoán Revenue và hỗ trợ ra quyết định marketing.

## Phạm vi project

Project hiện có 2 đề tài chính:

1. **Multi-Brand Marketing Campaign Performance Analysis**  
   Data Analysis / EDA / Business Analytics để phân tích hiệu quả brand, channel, campaign type, customer segment và xu hướng tháng.

2. **Revenue Prediction for Marketing Campaigns**  
   Machine Learning regression để dự đoán `Revenue` theo 2 scenario: pre-campaign và after-funnel.

## Mục tiêu

- So sánh Revenue, ROI, Acquisition Cost, CTR, CVR và CPA giữa các brand.
- Xác định channel và campaign type hiệu quả.
- Phân tích customer segment mang lại giá trị cao.
- Theo dõi xu hướng campaign theo tháng.
- Đưa ra business recommendations dựa trên dữ liệu.

## Workflow

```text
Raw data
-> Data cleaning
-> Feature engineering
-> EDA / KPI analysis
-> Business insights
-> Recommendations
-> Report / dashboard
```

## Cấu trúc chính

```text
data/raw/                                      Dữ liệu campaign gốc
data/processed/marketing_campaigns_clean.csv   Dữ liệu đã làm sạch
data/processed/marketing_campaigns_features.csv Dữ liệu có feature marketing
notebooks/01_eda.ipynb                         Notebook EDA khám phá dữ liệu
notebooks/02_business_analysis.ipynb            Notebook phân tích business
results/plots/eda/                             Biểu đồ 01-18 của EDA
results/plots/business/                        Biểu đồ 19-30 của Business Analysis
results/metrics/eda_summary.json               Summary EDA
results/metrics/business_summary.json          KPI và bảng tổng hợp business
reports/marketing_campaign_analysis_report.md  Báo cáo business cuối cùng
src/clean_data.py                              Chạy data cleaning
src/create_features.py                         Chạy feature engineering
src/run_eda.py                                 Tạo biểu đồ EDA ban đầu
src/build_business_analysis.py                 Tạo business analysis và report
```

## Chạy project

```bash
venv/bin/python src/clean_data.py
venv/bin/python src/create_features.py
venv/bin/python src/run_eda.py
venv/bin/python src/build_business_analysis.py
```

## KPI chính

- Total Revenue
- Average ROI
- Total Cost (Acquisition_Cost × Conversions)
- Average CTR
- Average CVR
- Average CPA (trung bình `Acquisition_Cost`, là chi phí trên một conversion)
- Aggregate CPA (Total Cost / tổng Conversions)
- Total Campaigns
- Revenue per Click

## Deliverables

- [Notebook EDA](notebooks/01_eda.ipynb)
- [Notebook Business Analysis](notebooks/02_business_analysis.ipynb)
- [EDA Summary](results/metrics/eda_summary.json)
- [Business Summary](results/metrics/business_summary.json)
- [Marketing Campaign Analysis Report](reports/marketing_campaign_analysis_report.md)

## Streamlit Dashboard

Dashboard theo dõi KPI, hiệu quả theo brand/channel/campaign type/segment, xu hướng tháng, EDA plots và business report.

Cài dependencies và chạy app:

```bash
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m streamlit run app/streamlit_app.py
```

App tự tìm CSV trong `data/processed/`, ưu tiên file có chữ `features` trong tên.


## Machine Learning / Revenue Prediction

Đề tài 2 mở rộng project sang bài toán **Revenue Prediction for Marketing Campaigns**. Phần này chạy sau EDA / Business Analytics và không thay đổi logic phân tích cũ.

### Mục tiêu

- Dự đoán `Revenue` của marketing campaign.
- So sánh hai scenario model:
  - **Pre-campaign model**: dùng thông tin biết trước khi campaign chạy, phục vụ planning.
  - **After-funnel model**: dùng thêm funnel metrics, là late-stage prediction để so sánh hiệu suất mô hình.

### Feature sets

Pre-campaign model dùng feature gốc:

```text
Brand, Campaign_Type, Target_Audience, Duration,
Channel_Used, Language,
Customer_Segment, Month, Quarter
```

Feature engineering bổ sung không leakage:

```text
Channel_Count
Is_Multi_Channel
Duration_Group
Month_Sin
Month_Cos
Brand_Campaign_Type
Brand_Customer_Segment
Channel_Campaign_Type
```

After-funnel model dùng toàn bộ feature pre-campaign và thêm:

```text
Impressions, Clicks, Leads, Conversions,
CTR, Lead_Rate, Conversion_Rate, Acquisition_Cost, Total_Cost
```

Các cột luôn bị loại để tránh leakage:

```text
Revenue
ROI
Revenue_per_Conversion
Revenue_per_Click
```

### Model hiện tại

Pipeline train các model:

```text
DummyRegressor
Ridge
RandomForestRegressor
XGBRegressor nếu môi trường có xgboost
```

Best model được chọn riêng cho từng scenario theo RMSE thấp nhất. Target được train bằng `log1p(Revenue)` và dự đoán được đổi ngược bằng `expm1()`.

### Train model

```bash
venv/bin/python src/train_revenue_prediction.py
```

Output chính:

```text
models/revenue_prediction/pre_campaign_model.joblib
models/revenue_prediction/after_funnel_model.joblib
models/revenue_prediction/model_metadata.json
results/metrics/revenue_prediction_summary.json
results/plots/ml/
notebooks/03_revenue_prediction.ipynb
reports/revenue_prediction_report.md
```

### Streamlit Dashboard

Chạy dashboard sau khi train:

```bash
venv/bin/python -m streamlit run app/streamlit_app.py
```

Mở tab **Revenue Prediction ML** để:

- Nhập feature và dự đoán Revenue.
- Xem metrics MAE, RMSE, R2, MAPE.
- So sánh model theo RMSE.
- Xem feature importance.
- Xem cây quyết định đại diện của Random Forest.

Streamlit chỉ load model đã train sẵn, không train model trong app.
