
# 🛍️ Shopper Spectrum
### Customer Segmentation & Product Recommendations in E-Commerce

<p align="center">
  <strong>Transforming e-commerce transactions into actionable customer intelligence.</strong>
</p>

<p align="center">
  <a href="https://shopper-spectrum-64u9ucqc3t8sqtvytghhmy.streamlit.app/">
    🚀 <strong>LIVE DEMO — EXPLORE SHOPPER SPECTRUM</strong>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Status-Deployed-success" />
</p>

---

## 📌 Project Overview

**Shopper Spectrum** is a machine learning-powered e-commerce analytics application designed to understand customer purchasing behaviour and generate personalized product recommendations.

The project combines **RFM-based customer segmentation using K-Means clustering** with a **product recommendation engine using collaborative filtering and K-Nearest Neighbours (KNN)**.

It helps transform historical retail transaction data into meaningful customer groups and product discovery insights.

## 🎯 Project Objectives

- Segment customers based on purchasing behaviour.
- Identify high-value, regular, and at-risk customers.
- Understand customer spending patterns and revenue contribution.
- Recommend similar products using historical purchase behaviour.
- Present machine learning insights through an interactive Streamlit dashboard.

## ✨ Key Features

### 1. Customer Segmentation

Uses RFM analysis:

| Metric | Description |
|---|---|
| Recency | Number of days since the customer's last purchase |
| Frequency | Number of distinct invoices/orders |
| Monetary | Total amount spent by the customer |

**Machine Learning workflow:**
1. Calculate customer-level RFM metrics.
2. Apply logarithmic transformation to Frequency and Monetary values.
3. Standardize features using StandardScaler.
4. Apply K-Means clustering.
5. Interpret and label the resulting customer segments.

**Identified customer segments:**

| Segment | Customers | Revenue Contribution |
|---|---:|---:|
| High-Value Customers | 1,320 | 81.57% |
| At-Risk Customers | 981 | 4.38% |
| Regular / Occasional Customers | 2,037 | 14.04% |

Three clusters were selected, achieving a silhouette score of **0.4157**.

### 2. Product Recommendation Engine

A collaborative filtering-based recommendation system using:

- Customer–product purchase matrix
- Binary purchase interactions
- Sparse matrix representation
- Cosine similarity
- K-Nearest Neighbours

The engine identifies products with similar customer purchasing patterns and recommends relevant alternatives.

**Example:**

For `WHITE HANGING HEART T-LIGHT HOLDER`, the system identifies related products such as:

- RED HANGING HEART T-LIGHT HOLDER
- CANDLEHOLDER PINK HANGING HEART
- HEART OF WICKER LARGE
- HEART OF WICKER SMALL
- WOODEN PICTURE FRAME WHITE FINISH

### 3. Interactive Streamlit Dashboard

The application brings the machine learning models together in an interactive interface.

Users can:
- Explore customer analytics and segment profiles.
- Enter RFM values to predict a customer's segment.
- Select a product to discover similar products.
- View recommendation similarity scores.
- Explore business insights and revenue contribution.

## 📊 Dataset & Project Insights

The analysis was performed on an online retail transaction dataset.

| Metric | Result |
|---|---:|
| Original transaction records | 541,909 |
| Cleaned transaction records | 392,692 |
| Unique customers | 4,338 |
| Unique products | 3,665 |
| Unique invoices | 18,532 |
| Countries represented | 37 |
| Total revenue | 8,887,208.89 |

Additional insights:
- The United Kingdom contributed approximately 82% of total revenue.
- November recorded the highest monthly revenue in the analysed period.
- Customer spending was highly skewed, highlighting the importance of customer segmentation.

## 🧠 Model Evaluation

### K-Means Clustering

The number of clusters was evaluated using silhouette scores.

| Clusters | Silhouette Score |
|---|---:|
| 2 | 0.4062 |
| 3 | 0.4157 |

The three-cluster solution achieved the highest score among the evaluated options.

### Product Recommendations

The recommendation engine was tested across 100 popular products.

- Successful recommendation generation: 100/100 products.
- Average similarity score: 0.4438.

**Note:** Cosine similarity measures product-pattern similarity; it is not the same as recommendation accuracy, precision, or recall.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Clustering | K-Means |
| Recommendation System | Collaborative Filtering, KNN |
| Similarity Measurement | Cosine Similarity |
| Sparse Data Processing | SciPy |
| Web Application | Streamlit |
| Development Environment | Google Colab |
| Version Control | Git & GitHub |
| Deployment | Streamlit Community Cloud |

## 📂 Project Structure

```text
ShopperSpectrum/
│
├── app.py
│
├── shopper_spectrum_models.pkl
│
├── customer_segment_profile.csv
│
├── revenue_contribution.csv
│
├── sample_recommendations.csv
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

## ⚙️ Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Harshita0412/shopper-spectrum.git
```

### 2. Navigate to the project directory

```bash
cd shopper-spectrum
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

## 🌐 Live Deployment

Explore the deployed application:

### 👉 https://shopper-spectrum-64u9ucqc3t8sqtvytghhmy.streamlit.app/

The application is hosted using **Streamlit Community Cloud** and connected to this GitHub repository.

## 🔮 Future Enhancements

- Improve recommendation evaluation using Precision@K and Recall@K.
- Introduce personalized recommendations based on individual customer history.
- Explore alternative clustering algorithms.
- Add customer lifetime value prediction.
- Integrate real-time purchasing behaviour.
- Develop advanced business intelligence dashboards.

## 👩‍💻 Author

**Harshita Mishra**

Machine Learning | Data Analytics | Customer Intelligence

- GitHub: [@Harshita0412](https://github.com/Harshita0412)
- Project Repository: [Shopper Spectrum](https://github.com/Harshita0412/shopper-spectrum)
- Live Application: [Shopper Spectrum Dashboard](https://shopper-spectrum-64u9ucqc3t8sqtvytghhmy.streamlit.app/)

---

<p align="center">
  <strong>SHOPPER SPECTRUM</strong><br/>
  Turning Customer Data into Smarter Decisions.
</p>

<p align="center">
  © 2026 Harshita Mishra. All Rights Reserved.
</p>
