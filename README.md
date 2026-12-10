
# Shopper Spectrum
## Customer Segmentation and Product Recommendation System

### Project Overview
Shopper Spectrum is a machine learning-based e-commerce analytics project that identifies customer purchasing behaviour and recommends similar products.

### Business Objectives
- Segment customers based on purchasing behaviour.
- Identify high-value and at-risk customers.
- Understand revenue contribution across customer segments.
- Recommend relevant products using collaborative filtering.

### Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Streamlit
- Joblib

### Machine Learning Methodology

#### 1. Customer Segmentation
RFM analysis was performed using:
- Recency: Days since the customer's last purchase.
- Frequency: Number of unique invoices.
- Monetary: Total customer spending.

Log transformation was applied to Frequency and Monetary values, followed by StandardScaler and K-Means clustering.

Final clustering results:
- Number of clusters: 3
- Silhouette score: 0.4157
- Customers segmented: 4,338

#### 2. Product Recommendation
Item-based collaborative filtering was implemented using:
- Customer-product purchase matrix
- Binary purchase behaviour
- Cosine similarity
- Scikit-learn Nearest Neighbors

The system generates five similar product recommendations.

Average similarity score on the 100-product evaluation sample: 0.4438.

### Customer Segment Insights

| Segment | Customers | Revenue Contribution |
|---|---:|---:|
| High-Value Customers | 1,320 | 81.57% |
| At-Risk Customers | 981 | 4.38% |
| Regular / Occasional Customers | 2,037 | 14.04% |

### Project Structure

```text
ShopperSpectrum/
│
├── app.py
├── requirements.txt
├── README.md
├── shopper_spectrum_models.pkl
├── customer_segment_profile.csv
├── revenue_contribution.csv
└── sample_recommendations.csv
