# ecommerce-sales-dashboard
E-Commerce Sales Analytics Dashboard using Streamlit
# 📊 E-Commerce Sales Analytics Dashboard

A high-performance, interactive Streamlit web application designed to analyze online retail data, extract core business metrics, and utilize machine learning for customer segmentation and sales forecasting.

## 🚀 Key Features

- **Dynamic Filtering:** Filter over hundreds of thousands of retail records instantly by Date Range, Country, and Top Products.
- **Core KPIs:** Automatically calculates real-time **Total Revenue**, **Total Orders**, **Average Order Value**, and **Unique Customers**.
- **Interactive Visualizations (Plotly):**
  - Time-series monthly revenue trends.
  - Horizontal bar-charts highlighting top-selling items.
  - Geographical distribution of regional revenue mapping.
- **Machine Learning Integrations:**
  - **Sales Forecasting:** Utilizes Scikit-Learn's `LinearRegression` to plot a 30-day forward-looking predictive mathematical trajectory based on historical volume.
  - **Customer Segmentation:** Applies robust RFM (Recency, Frequency, Monetary) style `K-Means Clustering` to automatically group your clientele explicitly into "Low", "Mid", and "High" value strategic buckets based on behavioral spending logic.
- **Executive Business Intelligence:** Auto-generates actionable, strategy-driven text insight readouts including:
  - Overall Retention Rates (with intuitive loyalty indicators).
  - Calculated "High-Value" Customer concentration percentages.
  - Exact historical Peak Revenue Day identifications.
- **Data Exporting:** Built-in UX options allowing stakeholders to securely download their manipulated filtered data directly to CSV.

## 🛠️ Technology Stack
- **Python** 
- **Streamlit** (UI Engine / Frontend)
- **Pandas** (Data Transformation, Cleaning & Feature Engineering)
- **Plotly Express** (Interactive Charting)
- **Scikit-Learn** (Clustering Algorithms & Linear Models)

## 📥 Installation & Running Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd <your-repo-directory>
   ```

2. **Install the dependencies:**
   It is highly recommended to use a virtual environment. Install the libraries listed in the requirements file:
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Dependency:**
   Ensure the core dataset `sample_data.csv` is correctly situated inside the main project directory.

4. **Run the Application:**
   Start the interactive Streamlit server natively:
   ```bash
   streamlit run app.py
   ```
   *The dashboard will automatically launch in your default web browser.*

## 🧠 Strategic Business Understanding
This dashboard was purposefully engineered to transition beyond basic graphing and actively present tangible corporate value. It achieves this by:
- Contextualizing customer **Retention Rates** rather than just raw acquisition counts.
- Translating strictly statistical parameters from Unsupervised Learning (K-Means) directly into easily digestible, human-readable business classes.
- Safely handling UI rendering edge-cases (e.g. data wiping) with proactive failure safeguards.

---
*Developed as a comprehensive demonstration of Full-Stack Data Analytics & Machine Learning product building by Jai.*

