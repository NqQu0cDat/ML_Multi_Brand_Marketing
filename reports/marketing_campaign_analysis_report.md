# Multi-Brand Marketing Campaign Performance Analysis

## 1. Project Overview

Phân tích hiệu quả chiến dịch marketing của Nykaa, Purplle và Tira nhằm đánh giá hiệu suất theo brand, channel, campaign type, customer segment và thời gian. Đây là bài toán Data Analysis / EDA / Business Analytics; chưa sử dụng Machine Learning.

## 2. Dataset Overview

- Số chiến dịch: **166,665**
- Số brand: **3**
- Khoảng thời gian: **2024-07-01 đến 2025-06-24**
- Dữ liệu sau cleaning và feature engineering không có missing values.
- Lưu ý: tháng 06/2025 chỉ có dữ liệu đến ngày 24/06/2025.

## 3. Key KPI Summary

| KPI | Giá trị |
|---|---:|
| Total Revenue | 85,650,246,071 |
| Average ROI | 2.691 |
| Total Cost | 29,128,207,786 |
| Average CTR | 8.50% |
| Average CVR | 54.96% |
| Average CPA | 376.095 |
| Aggregate CPA | 169.831 |
| Total Conversions | 171,513,099 |
| Total Campaigns | 166,665 |
| Revenue per Click | 109.640 |

**Hai cách tính CPA** (coi một conversion là một đơn):

- `Acquisition_Cost` là chi phí trên một conversion; Total Cost = Acquisition_Cost × Conversions (khớp với cột ROI).
- **Average CPA**: trung bình CPA của từng campaign, mỗi campaign có trọng số như nhau.
- **Aggregate CPA**: Total Cost / tổng Conversions, cho biết chi phí thực tế trên mỗi conversion của cả nhóm. Dùng chỉ số này khi so sánh ngân sách.

## 4. Brand Performance Analysis

- **Nykaa** có tổng Revenue cao nhất: **28,656,364,282**.
- **Nykaa** có Average ROI cao nhất: **2.714**.
- **Nykaa** có Aggregate CPA thấp nhất: **169.030**.
- Khoảng cách hiệu suất giữa ba brand tương đối nhỏ; Nykaa dẫn đầu nhưng chưa vượt trội tuyệt đối.

![Revenue by Brand](../results/plots/eda/03_revenue_by_brand.png)

![CTR and CVR by Brand](../results/plots/business/21_ctr_cvr_by_brand.png)

## 5. Channel Performance Analysis

- **Email** tạo tổng Revenue cao nhất: **4,903,318,280**.
- **Email, Google, Instagram** có Average ROI cao nhất: **2.866**.
- **Facebook, WhatsApp** có Aggregate CPA thấp nhất: **164.480**.
- Nên đánh giá đồng thời ROI, CPA và quy mô campaign; channel có ROI cao nhưng volume thấp chưa chắc phù hợp để scale ngay.

![Revenue by Channel](../results/plots/eda/05_revenue_by_channel_used.png)

![CPA by Channel](../results/plots/business/30_cpa_by_channel_used.png)

## 6. Campaign Type Analysis

- **Paid Ads** tạo Revenue cao nhất: **17,238,518,867**.
- **Paid Ads** có Average ROI cao nhất: **2.715**.
- **Social Media** có Aggregate CPA thấp nhất: **168.701**.
- Chênh lệch giữa các campaign type nhỏ; chưa đủ cơ sở để chuyển ngân sách lớn chỉ dựa trên loại campaign.

![Revenue by Campaign Type](../results/plots/eda/07_revenue_by_campaign_type.png)

![Average ROI by Campaign Type](../results/plots/business/22_average_roi_by_campaign_type.png)

## 7. Customer Segment Analysis

- **College Students** tạo Revenue cao nhất: **17,243,247,161**.
- **Working Women** có Average ROI cao nhất: **2.711**.
- **Youth** có Average CVR cao nhất: **55.07%**.

![Revenue by Customer Segment](../results/plots/eda/08_revenue_by_customer_segment.png)

![Brand x Customer Segment](../results/plots/business/26_heatmap_brand_customer_segment_revenue.png)

## 8. Monthly Trend Analysis

- Tháng có Revenue cao nhất là **2024-08** với **7,755,913,972**.
- Tháng có Average ROI cao nhất là **2025-02** với ROI **2.758**.
- Revenue và campaign count nhìn chung ổn định giữa các tháng đầy đủ.
- Không nên kết luận Revenue giảm mạnh trong 06/2025 vì tháng này chưa đủ dữ liệu.

![Revenue Trend](../results/plots/eda/09_revenue_trend_by_month.png)

![ROI Trend](../results/plots/business/27_roi_trend_by_month.png)

## 9. Key Insights

1. Nykaa dẫn đầu cả Total Revenue và Average ROI, nhưng mức chênh lệch so với Purplle và Tira khá nhỏ.
2. Email tạo Revenue tổng cao nhất, trong khi tổ hợp channel có thể đạt ROI hoặc Aggregate CPA tốt hơn ở quy mô campaign thấp hơn.
3. **23.7%** campaign có ROI âm; nhóm này dùng **28.6%** tổng chi phí nhưng chỉ mang về **5.4%** Revenue.
4. College Students tạo Revenue cao nhất; Working Women có ROI tốt; Youth có CVR tốt nhất.
5. Revenue theo tháng tương đối ổn định. Dữ liệu tháng 06/2025 là dữ liệu tháng chưa hoàn chỉnh.
6. Campaign có CPA cao thường có ROI thấp; cần đặt ngưỡng CPA thay vì chỉ tăng ngân sách.

## 10. Business Recommendations

1. Tăng ngân sách thử nghiệm cho Nykaa và Paid Ads theo từng đợt nhỏ, theo dõi ROI và CPA trước khi scale lớn.
2. Duy trì Email để bảo vệ quy mô Revenue; đồng thời thử nghiệm các channel combination có ROI cao và CPA thấp.
3. Ưu tiên College Students cho mục tiêu Revenue, Working Women cho mục tiêu ROI và Youth cho mục tiêu conversion.
4. Thiết lập dashboard theo tháng cho Revenue, ROI, CPA, CTR và CVR; không đánh giá tháng chưa hoàn chỉnh như tháng đầy đủ.
5. Rà soát các campaign có CPA cao và ROI âm để điều chỉnh targeting, creative hoặc dừng sớm.

## Caveats

- Phân tích hiện tại là mô tả, không chứng minh quan hệ nhân quả.
- Các nhóm có số lượng campaign khác nhau; cần xem xét volume trước khi scale.
- Chênh lệch KPI nhỏ cần được kiểm định thêm bằng A/B testing hoặc statistical testing.
