# Multi-Brand Marketing Campaign Performance Analysis

Project Data Analyst phân tích **166,665 chiến dịch marketing** của Nykaa, Purplle và Tira (2024-07-01 đến 2025-06-24): làm sạch dữ liệu, tạo feature, phân tích KPI, so doanh thu thực tế với doanh thu kỳ vọng và trình bày trên dashboard Streamlit.

```text
Raw data -> Cleaning -> Feature engineering -> EDA / KPI -> Business insights
         -> Expected Revenue & Revenue Lift -> Report / Dashboard
```

## Key Business Insights

| KPI toàn bộ dữ liệu | Giá trị |
|---|---:|
| Total Revenue | 85,650,246,071 |
| Total Cost | 29,128,207,786 |
| Total Conversions | 171,513,099 |
| Average ROI | 2.691 |
| Average CTR / CVR | 8.50% / 54.96% |
| Average CPA / Aggregate CPA | 376.1 / 169.8 |

1. **Ba brand gần như ngang nhau.** Nykaa dẫn đầu Revenue (28.66 tỷ, so với 28.54 tỷ của Purplle và 28.45 tỷ của Tira), Average ROI (2.714) và Aggregate CPA (169.0, so với 170.1 và 170.4). Chênh lệch này quá nhỏ để coi Nykaa là vượt trội.
2. **Kênh đơn tạo quy mô, tổ hợp kênh có CPA tốt hơn.** Email có Revenue cao nhất (4.90 tỷ). Facebook + WhatsApp có Aggregate CPA thấp nhất (164.5), Google + WhatsApp cao nhất (178.5).
3. **Campaign lỗ là chỗ đáng xử lý nhất.** 23.7% campaign có ROI âm; nhóm này dùng 28.6% tổng chi phí nhưng chỉ mang về 5.4% Revenue.
4. **Cách tính CPA làm kết quả khác hẳn nhau.** Average CPA là 376.1, Aggregate CPA là 169.8. Khi so ngân sách nên dùng Aggregate CPA.
5. **Thông tin biết trước chiến dịch không giải thích được Revenue.** Không thuật toán nào hơn việc đoán bằng doanh thu trung bình (R² ≈ 0), nên chưa thể dựa vào brand, kênh hay loại campaign để dự báo doanh thu từng chiến dịch.

Phân tích mang tính mô tả, không chứng minh quan hệ nhân quả. Tháng 06/2025 chỉ có dữ liệu đến ngày 24 nên không so trực tiếp với tháng đầy đủ.

## Trực quan hoá

![CTR và CVR theo brand](results/plots/business/21_ctr_cvr_by_brand.png)

*CTR và CVR của ba brand gần như bằng nhau.*

<img src="results/plots/business/30_cpa_by_channel_used.png" alt="Aggregate CPA theo kênh" width="600">

*Aggregate CPA theo 41 giá trị kênh: từ 164.5 (Facebook + WhatsApp) đến 178.5 (Google + WhatsApp).*

![ROI theo loại campaign](results/plots/business/22_average_roi_by_campaign_type.png)

*Paid Ads có Average ROI cao nhất (2.715), Influencer thấp nhất (2.649).*

![Revenue theo brand và phân khúc khách hàng](results/plots/business/26_heatmap_brand_customer_segment_revenue.png)

*Revenue theo từng cặp brand và phân khúc khách hàng.*

![So sánh RMSE giữa các thuật toán](results/plots/ml/35_model_comparison_rmse.png)

*RMSE trên tập test: không thuật toán nào hơn mốc trung bình (`dummy_mean`).*

![Phân phối Revenue Lift](results/plots/ml/41_revenue_lift_distribution.png)

*Phân phối Revenue Lift so với Expected Revenue.*

## Data Cleaning & Feature Engineering Highlights

**Cleaning**

- Gộp dữ liệu 3 brand, thêm cột `Brand`, chuẩn hoá ngày và kênh: `Channel_Used` từ 156 cách ghi còn 41 giá trị.
- Định danh mỗi dòng bằng `Brand`, `Campaign_ID`, `Date`, `Channel_Used`, `Customer_Segment`; không có dòng trùng.
- Kiểm tra logic funnel (Impressions ≥ Clicks ≥ Leads ≥ Conversions): không có vi phạm.
- Không loại dòng nào. 39,523 dòng ROI âm được giữ lại vì đó là campaign lỗ, không phải lỗi dữ liệu.

**Feature engineering**

- Funnel và chi phí: `CTR`, `Lead_Rate`, `Conversion_Rate`, `Revenue_per_Click`, `Revenue_per_Conversion`, `Total_Cost = Acquisition_Cost × Conversions` (khớp với cột ROI).
- Thời gian: `Year`, `Month`, `Day`, `DayOfWeek`, `Quarter`.
- Cho model: `Channel_Used` được tách thành `Channel_Count` và `Is_Multi_Channel`; `Month_Sin` và `Month_Cos` giữ tính chu kỳ (tháng 12 gần tháng 1).
- **Average CPA** là trung bình `Acquisition_Cost` của từng campaign (mỗi campaign trọng số như nhau). **Aggregate CPA** là Total Cost / tổng Conversions (chi phí thực tế trên mỗi conversion của cả nhóm).

## Expected Revenue & Revenue Lift

Model pre-campaign chỉ dùng thông tin biết **trước** khi chiến dịch chạy, làm mốc kỳ vọng:

```text
Revenue_Lift_Pct = (Revenue - Expected_Revenue) / Expected_Revenue * 100
```

- **Chống leakage:** không dùng Revenue, ROI, các chỉ số funnel, `Acquisition_Cost`, `Total_Cost` hay `Engagement_Score`.
- **Chia theo thời gian 5:3:2:** train (đến 2024-12-20), test để chọn thuật toán (đến 2025-04-03), backtest chỉ để kiểm tra.
- **So sánh:** trung bình doanh thu, Ridge log, Gamma GLM, Random Forest, HistGradientBoosting, XGBoost.
- **Kết quả:** `dummy_mean` có RMSE test thấp nhất (489,224); R² backtest -0.0003.
- **Lift trên toàn bộ dữ liệu** (Expected dự đoán Out-of-Fold): trung vị -30.1%, 35.7% campaign vượt kỳ vọng.

**Giới hạn:** Expected Revenue gần như giống nhau giữa các campaign (khoảng 514 nghìn), nên Lift chủ yếu phản ánh doanh thu cao hay thấp. Không dùng Lift để kết luận campaign được vận hành tốt hay kém. Dashboard và báo cáo có thêm mốc trung bình theo Brand × Channel × Campaign Type để đối chiếu.

## Chạy project

Dữ liệu không nằm trong repo. Đặt 3 file sau vào `data/raw/`:

```text
nykaa_campaign_data.csv
purplle_campaign_data.csv
tira_campaign_data.csv
```

Cài đặt:

```bash
python -m venv venv
```

```bash
venv/bin/python -m pip install -r requirements.txt
```

Chạy pipeline:

```bash
venv/bin/python src/clean_data.py
venv/bin/python src/create_features.py
venv/bin/python src/run_eda.py
venv/bin/python src/build_business_analysis.py
venv/bin/python src/train_revenue_prediction.py
```

Mở dashboard:

```bash
venv/bin/python -m streamlit run app/streamlit_app.py
```

Dashboard gồm KPI theo brand, kênh, loại campaign, phân khúc và tháng; tab **Revenue Prediction ML** để xem campaign vượt hoặc dưới kỳ vọng, so sánh thuật toán và dự đoán Expected Revenue (vì model được chọn là trung bình, form luôn trả cùng một giá trị). App chỉ load model đã train.

## Cấu trúc và tài liệu

```text
app/          Dashboard Streamlit
data/         raw/ và processed/ (không commit dữ liệu)
models/       Model pre-campaign đã train
notebooks/    EDA, Business Analysis, Revenue Prediction
reports/      Báo cáo business và Revenue Lift
results/      metrics/ (JSON) và plots/ (eda, business, ml)
src/          Script pipeline và utils/
```

- [Báo cáo phân tích marketing](reports/marketing_campaign_analysis_report.md)
- [Báo cáo Expected Revenue và Revenue Lift](reports/revenue_prediction_report.md)
- [Notebook EDA](notebooks/01_eda.ipynb)
- [Notebook Business Analysis](notebooks/02_business_analysis.ipynb)
- [Notebook Revenue Prediction](notebooks/03_revenue_prediction.ipynb)
