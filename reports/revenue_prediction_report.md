# Expected Revenue và Revenue Lift

## 1. Mục tiêu

Lập mốc doanh thu kỳ vọng chỉ từ thông tin biết **trước** chiến dịch, rồi so với doanh thu thực tế:

`Revenue_Lift_Pct = (Revenue - Expected_Revenue) / Expected_Revenue * 100`

## 2. Kết luận chính

- Thuật toán được chọn: **dummy_mean** (RMSE thấp nhất trên tập test).
- `dummy_mean` được chọn nghĩa là không thuật toán nào hơn việc đoán bằng doanh thu trung bình.
- Feature biết trước chiến dịch **gần như không giải thích được Revenue**. Expected Revenue vì vậy gần như giống nhau giữa các campaign, và Lift chủ yếu phản ánh doanh thu cao hay thấp. Không dùng Lift để kết luận campaign được vận hành tốt hay kém.

## 3. Chia dữ liệu 5:3:2 theo thời gian

| Tập | Số dòng | Từ ngày | Đến ngày |
|---|---|---|---|
| train | 83,288 | 2024-07-01 | 2024-12-20 |
| test | 49,806 | 2024-12-21 | 2025-04-03 |
| backtest | 33,571 | 2025-04-04 | 2025-06-24 |

Model train trên tập train; tập test để chọn thuật toán; backtest chỉ để kiểm tra.

## 4. So sánh thuật toán

### Test

| Model | R2 | MAE | RMSE | MAPE |
|---|---|---|---|---|
| dummy_mean | -0.0000 | 354,793 | 489,224 | 181.2% |
| ridge_log | -0.1577 | 333,873 | 526,393 | 110.4% |
| gamma_glm | -0.0010 | 355,242 | 489,478 | 181.5% |
| random_forest | -0.0007 | 355,120 | 489,397 | 181.4% |
| hist_gb_gamma | -0.0001 | 354,796 | 489,258 | 181.1% |
| xgboost_gamma | -0.0021 | 355,133 | 489,742 | 181.2% |

### Backtest

| Model | R2 | MAE | RMSE | MAPE |
|---|---|---|---|---|
| dummy_mean | -0.0003 | 349,959 | 476,759 | 183.7% |
| ridge_log | -0.1281 | 325,314 | 506,315 | 116.4% |
| gamma_glm | -0.0021 | 353,260 | 477,200 | 187.9% |
| random_forest | -0.0008 | 350,478 | 476,879 | 184.2% |
| hist_gb_gamma | -0.0003 | 349,958 | 476,763 | 183.6% |
| xgboost_gamma | -0.0013 | 350,238 | 476,998 | 183.8% |

![So sánh RMSE](../results/plots/ml/35_model_comparison_rmse.png)

## 5. Vì sao thích hợp, vì sao không

### dummy_mean (được chọn)

- Giả định: Mọi campaign có cùng kỳ vọng bằng doanh thu trung bình.
- Thích hợp: Là mốc sàn: thuật toán nào không hơn nó thì feature không mang thông tin.
- Không thích hợp: Không phân biệt được campaign nào với campaign nào.
- Đo được: RMSE test thấp hơn mốc trung bình **0.00%** (số âm là kém hơn), R2 backtest **-0.0003**.

### ridge_log

- Giả định: Quan hệ tuyến tính trên log(Revenue).
- Thích hợp: Đơn giản, chịu được Revenue lệch phải.
- Không thích hợp: Đổi ngược từ log cho ra trung bình nhân, thấp hơn trung bình thật, nên Lift bị đẩy lên.
- Đo được: RMSE test thấp hơn mốc trung bình **-7.60%** (số âm là kém hơn), R2 backtest **-0.1281**.

### gamma_glm

- Giả định: Revenue dương, phương sai tăng theo giá trị; liên kết log.
- Thích hợp: Dự đoán đúng trung bình Revenue, hệ số đọc được theo phần trăm.
- Không thích hợp: Chỉ bắt được hiệu ứng nhân đơn giản; không tạo ra tín hiệu khi feature không có.
- Đo được: RMSE test thấp hơn mốc trung bình **-0.05%** (số âm là kém hơn), R2 backtest **-0.0021**.

### random_forest

- Giả định: Không giả định dạng quan hệ.
- Thích hợp: Tự tìm tương tác giữa các thuộc tính.
- Không thích hợp: Dễ học nhiễu khi tín hiệu yếu; khó giải thích; file model lớn hơn.
- Đo được: RMSE test thấp hơn mốc trung bình **-0.04%** (số âm là kém hơn), R2 backtest **-0.0008**.

### hist_gb_gamma

- Giả định: Cộng dồn nhiều cây nhỏ, hàm mất mát Gamma.
- Thích hợp: Hợp target dương lệch phải và bắt được tương tác.
- Không thích hợp: Cần tinh chỉnh; với tín hiệu yếu dễ kém hơn mốc trung bình.
- Đo được: RMSE test thấp hơn mốc trung bình **-0.01%** (số âm là kém hơn), R2 backtest **-0.0003**.

### xgboost_gamma

- Giả định: Boosting với mục tiêu Gamma.
- Thích hợp: Mạnh trên dữ liệu bảng khi có tín hiệu.
- Không thích hợp: Thêm thư viện phụ thuộc; không hơn gì nếu feature không có thông tin.
- Đo được: RMSE test thấp hơn mốc trung bình **-0.11%** (số âm là kém hơn), R2 backtest **-0.0013**.

## 6. Backtest theo tháng (dummy_mean)

| Tháng | Số campaign | Actual | Expected | Lift % |
|---|---|---|---|---|
| 2025-04 | 13,161 | 6,645,211,557 | 6,781,606,484 | -2.01 |
| 2025-05 | 14,948 | 7,620,354,088 | 7,702,412,714 | -1.07 |
| 2025-06 | 5,462 | 2,774,288,952 | 2,814,462,018 | -1.43 |

## 7. Revenue Lift trên toàn bộ dữ liệu

Expected Revenue dự đoán Out-of-Fold 5 fold (fold chia ngẫu nhiên, không theo thời gian).
Cột "nhóm" là mốc trung bình theo Brand x Channel_Used x Campaign_Type.

- Lift trung vị: **-30.1%**; campaign vượt kỳ vọng: **35.7%**.
- R2 Out-of-Fold của model: **-0.0000**; của mốc nhóm: **-0.0050**.

![Phân phối Lift](../results/plots/ml/41_revenue_lift_distribution.png)

### Top 10 vượt kỳ vọng

| Campaign_ID | Brand | Channel_Used | Campaign_Type | Revenue | Expected | Lift % | Lift % (nhóm) |
|---|---|---|---|---|---|---|---|
| NY-CMP-13007 | Nykaa | Email, Facebook, YouTube | Paid Ads | 4,579,910 | 513,992 | 791.0 | 935.1 |
| TI-CMP-42309 | Tira | YouTube | Paid Ads | 4,517,478 | 513,992 | 778.9 | 840.6 |
| NY-CMP-44157 | Nykaa | YouTube | SEO | 4,412,709 | 514,202 | 758.2 | 778.5 |
| PU-CMP-22268 | Purplle | WhatsApp, YouTube | Paid Ads | 4,345,920 | 513,437 | 746.4 | 789.0 |
| NY-CMP-38379 | Nykaa | Instagram | Influencer | 4,326,120 | 513,992 | 741.7 | 718.9 |
| TI-CMP-33733 | Tira | Facebook, WhatsApp | SEO | 4,277,700 | 513,605 | 732.9 | 682.8 |
| NY-CMP-6741 | Nykaa | WhatsApp | Paid Ads | 4,264,178 | 513,437 | 730.5 | 719.4 |
| TI-CMP-52788 | Tira | Email, Facebook | Influencer | 4,231,273 | 514,296 | 722.7 | 684.6 |
| TI-CMP-27796 | Tira | Google, YouTube | Email | 4,207,876 | 514,202 | 718.3 | 841.2 |
| PU-CMP-36294 | Purplle | Instagram | Influencer | 4,195,620 | 514,296 | 715.8 | 680.8 |

### Top 10 dưới kỳ vọng

| Campaign_ID | Brand | Channel_Used | Campaign_Type | Revenue | Expected | Lift % | Lift % (nhóm) |
|---|---|---|---|---|---|---|---|
| TI-CMP-29039 | Tira | Email | Email | 3,895 | 514,202 | -99.2 | -99.3 |
| PU-CMP-17910 | Purplle | Email, WhatsApp, YouTube | SEO | 6,061 | 513,605 | -98.8 | -98.9 |
| TI-CMP-20738 | Tira | Email, Instagram, WhatsApp | Influencer | 6,072 | 513,437 | -98.8 | -98.9 |
| NY-CMP-24406 | Nykaa | Facebook, YouTube | Paid Ads | 6,183 | 513,992 | -98.8 | -98.8 |
| TI-CMP-22313 | Tira | Instagram | Paid Ads | 6,240 | 513,992 | -98.8 | -98.8 |
| PU-CMP-15953 | Purplle | Email, Facebook, YouTube | Email | 6,902 | 514,296 | -98.7 | -98.6 |
| TI-CMP-56201 | Tira | Facebook, WhatsApp, YouTube | Email | 6,987 | 514,202 | -98.6 | -98.7 |
| PU-CMP-34715 | Purplle | Google | Paid Ads | 7,106 | 513,437 | -98.6 | -98.7 |
| TI-CMP-15259 | Tira | Facebook, WhatsApp, YouTube | Social Media | 7,245 | 513,437 | -98.6 | -98.7 |
| PU-CMP-24764 | Purplle | Google | Influencer | 7,350 | 513,992 | -98.6 | -98.5 |

## 8. Giới hạn

- Lift là chênh lệch so với mốc dự đoán, không chứng minh nguyên nhân.
- Loại khỏi feature: Revenue, ROI, Revenue_per_Conversion, Revenue_per_Click, Impressions, Clicks, Leads, Conversions, CTR, Lead_Rate, Conversion_Rate, Acquisition_Cost, Total_Cost, Engagement_Score.
