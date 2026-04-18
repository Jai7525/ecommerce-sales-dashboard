import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
import numpy as np
import datetime

# 📝 Page Configuration
st.set_page_config(page_title="E-Commerce Sales Dashboard", page_icon="📊", layout="wide")

# 1. Data Cleaning & Loading
@st.cache_data
def load_data():
    # Load dataset
    df = pd.read_csv("sample_data.csv", encoding="ISO-8859-1")
    
    # Remove missing values
    df.dropna(inplace=True)
    
    # Remove negative or zero Quantity and UnitPrice
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    
    # Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # Create new column "sales"
    df['sales'] = df['Quantity'] * df['UnitPrice']
    
    # Create "month" and "date" columns
    df['month'] = df['InvoiceDate'].dt.to_period('M')
    df['date'] = df['InvoiceDate'].dt.date
    
    return df

with st.spinner("Loading and cleaning data..."):
    try:
        df = load_data()
    except FileNotFoundError:
        st.error("Dataset not found! Please make sure 'sample_data.csv' exists.")
        st.stop()

# Pro-level Edge Case
if df.empty:
    st.error("Dataset is empty after cleaning!")
    st.stop()

# 2. Dashboard UI - Top Header
st.title("📊 E-Commerce Sales Dashboard")
st.markdown("### 📊 Business Performance Overview")

# ----- Sidebar Filters -----
st.sidebar.header("Filters")

min_date = df['date'].min()
max_date = df['date'].max()
date_range = st.sidebar.date_input("Date range", [min_date, max_date], min_value=min_date, max_value=max_date)

countries = st.sidebar.multiselect("Country (Region)", options=sorted(df['Country'].unique()), default=df['Country'].unique())

top_products_list = df['Description'].value_counts().head(50).index
products = st.sidebar.multiselect("Product (Top 50)", options=top_products_list)

# Apply filters
filtered_df = df.copy()

if len(date_range) == 2:
    filtered_df = filtered_df[(filtered_df['date'] >= date_range[0]) & (filtered_df['date'] <= date_range[1])]

if countries:
    filtered_df = filtered_df[filtered_df['Country'].isin(countries)]

if products:
    filtered_df = filtered_df[filtered_df['Description'].isin(products)]

if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# 3. KPIs
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

total_revenue = filtered_df['sales'].sum()
total_orders = filtered_df['InvoiceNo'].nunique()
avg_order_val = total_revenue / total_orders if total_orders > 0 else 0
unique_customers = filtered_df['CustomerID'].nunique()

with col1:
    st.metric(label="Total Revenue", value=f"${total_revenue:,.2f}")
with col2:
    st.metric(label="Total Orders", value=f"{total_orders:,}")
with col3:
    st.metric(label="Average Order Value", value=f"${avg_order_val:,.2f}")
with col4:
    st.metric(label="Unique Customers", value=f"{unique_customers:,}")

st.markdown("---")

# 4. Analysis (Charts)
st.subheader("📈 Data Analysis")

monthly_revenue = filtered_df.groupby('month')['sales'].sum().reset_index()
monthly_revenue = monthly_revenue.sort_values(by='month')
monthly_revenue['month'] = monthly_revenue['month'].astype(str)

top_products = filtered_df.groupby('Description')['sales'].sum().reset_index().sort_values(by='sales', ascending=False)
country_revenue = filtered_df.groupby('Country')['sales'].sum().reset_index().sort_values(by='sales', ascending=False)

c1, c2 = st.columns(2)

with c1:
    fig_monthly = px.line(monthly_revenue, x='month', y='sales', markers=True, title="Monthly Revenue Trend",
                          labels={'month': 'Month', 'sales': 'Revenue ($)'})
    st.plotly_chart(fig_monthly, use_container_width=True)

with c2:
    top_5_products = top_products.head(5)
    fig_products = px.bar(top_5_products, x='sales', y='Description', orientation='h', title="Top 5 Products by Sales",
                          labels={'sales': 'Revenue ($)', 'Description': 'Product'})
    fig_products.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_products, use_container_width=True)

fig_country = px.bar(country_revenue, x='Country', y='sales', title="Country-wise Revenue",
                     labels={'Country': 'Country', 'sales': 'Revenue ($)'})
fig_country.update_layout(xaxis_tickangle=-45)
st.plotly_chart(fig_country, use_container_width=True)

csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Download Filtered Data",
    data=csv,
    file_name='filtered_sales.csv',
    mime='text/csv',
)

st.markdown("---")

# 5. Machine Learning Insights
st.subheader("🤖 Predictive & ML Insights")

ml_c1, ml_c2 = st.columns(2)

with ml_c1:
    st.markdown("##### Sales Forecasting (Next 30 Days)")
    st.caption("⚠️ Forecast uses simple Linear Regression and may not capture seasonality.")
    
    with st.spinner("Generating forecast..."):
        daily_sales = filtered_df.groupby('date')['sales'].sum().reset_index()
        daily_sales['date'] = pd.to_datetime(daily_sales['date'])
        daily_sales = daily_sales.sort_values('date')
        
        if len(daily_sales) > 10:
            # Prepare data for Linear Regression
            daily_sales['ordinal'] = daily_sales['date'].map(datetime.datetime.toordinal)
            X = daily_sales[['ordinal']]
            y = daily_sales['sales']
            
            # Train model
            model = LinearRegression()
            model.fit(X, y)
            
            # Generate future dates
            last_date = daily_sales['date'].max()
            future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, 31)]
            future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
            
            # Predict
            predictions = model.predict(future_ordinals)
            # Ensure non-negative predictions
            predictions = np.maximum(predictions, 0)
            
            # Plot
            pred_df = pd.DataFrame({'date': future_dates, 'sales': predictions, 'type': 'Predicted'})
            daily_sales['type'] = 'Actual'
            
            combined_df = pd.concat([daily_sales[['date', 'sales', 'type']], pred_df], ignore_index=True)
            
            fig_forecast = px.line(combined_df, x='date', y='sales', color='type', title="30-Day Forecast (Linear Regression)")
            fig_forecast.update_traces(line=dict(dash='dash'), selector=dict(name='Predicted'))
            st.plotly_chart(fig_forecast, use_container_width=True)
        else:
            st.info("Not enough daily data points to generate a reliable forecast. Please expand the date range.")

with ml_c2:
    st.markdown("##### Customer Segmentation (K-Means)")
    with st.spinner("Segmenting customers..."):
        # RFM logic based on total spending and number of purchases
        cust_data = filtered_df.groupby('CustomerID').agg(
            total_spending=('sales', 'sum'),
            num_purchases=('InvoiceNo', 'nunique')
        ).reset_index()
        
        # Filter anomalies/extreme outliers potentially to make clusters more visible
        q_spend = cust_data['total_spending'].quantile(0.99)
        q_purch = cust_data['num_purchases'].quantile(0.99)
        filtered_cust_data = cust_data[(cust_data['total_spending'] <= q_spend) & (cust_data['num_purchases'] <= q_purch)].copy()
        
        if len(filtered_cust_data) >= 3:
            # Apply K-Means
            kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
            filtered_cust_data['Segment'] = kmeans.fit_predict(filtered_cust_data[['total_spending', 'num_purchases']])
            
            # Dynamically map labels (Low/Mid/High) based on spending logically 
            cluster_means = filtered_cust_data.groupby('Segment')['total_spending'].mean().sort_values()
            ordered_segments = cluster_means.index.tolist()
            segment_map = {
                ordered_segments[0]: "Low Value",
                ordered_segments[1]: "Mid Value",
                ordered_segments[2]: "High Value"
            }
            filtered_cust_data['Segment'] = filtered_cust_data['Segment'].map(segment_map)
            
            fig_clusters = px.scatter(filtered_cust_data, x='num_purchases', y='total_spending', color='Segment', 

                                      title="Customer Segments (Filtered Top 1%)",
                                      labels={'num_purchases': 'Number of Purchases', 'total_spending': 'Total Spending ($)'})
            st.plotly_chart(fig_clusters, use_container_width=True)
        else:
            st.info("Not enough customer data to perform segmentation algorithms.")

st.markdown("---")

# 6. Insights Section
st.subheader("💡 Key Business Insights")

top_selling_product = top_products.iloc[0]['Description'] if not top_products.empty else "N/A"
best_country = country_revenue.iloc[0]['Country'] if not country_revenue.empty else "N/A"

if len(monthly_revenue) >= 2:
    last_month_val = monthly_revenue.iloc[-1]['sales']
    prev_month_val = monthly_revenue.iloc[-2]['sales']
    if prev_month_val > 0:
        pct_change = ((last_month_val - prev_month_val) / prev_month_val) * 100
        trend_direction = "increased" if pct_change > 0 else "decreased"
        trend_text = f"Revenue **{trend_direction} by {abs(pct_change):.1f}%** from the prior recorded month."
    else:
        trend_text = "Revenue increased (previous recorded month had zero revenue)."
else:
    trend_text = "Not enough monthly data blocks to calculate a comparison trend."

insight_c1, insight_c2, insight_c3 = st.columns(3)
with insight_c1:
    st.success(f"🏆 **Top-Selling Product:**\n\n{top_selling_product}")
with insight_c2:
    st.success(f"🌍 **Best-Performing Region:**\n\n{best_country}")
with insight_c3:
    st.info(f"📈 **Revenue Trend:**\n\n{trend_text}")

st.markdown("---")
avg_spend = filtered_df['sales'].mean() if not filtered_df.empty else 0
top_category = filtered_df.groupby('Description')['sales'].sum().idxmax() if not filtered_df.empty else "N/A"

# 1. % Contribution of Top 5 Products
top5_revenue = top_products.head(5)['sales'].sum() if not top_products.empty else 0
total_revenue_all = filtered_df['sales'].sum()
contribution_pct = (top5_revenue / total_revenue_all) * 100 if total_revenue_all > 0 else 0

# 2. Customer Retention Metric
customer_orders = filtered_df.groupby('CustomerID')['InvoiceNo'].nunique()
repeat_customers = customer_orders[customer_orders > 1].count()
total_customers = customer_orders.count()
retention_rate = (repeat_customers / total_customers) * 100 if total_customers > 0 else 0

# 3. Peak Sales Day
if not filtered_df.empty:
    daily_sales_total = filtered_df.groupby('date')['sales'].sum()
    peak_day = daily_sales_total.idxmax()
    peak_value = daily_sales_total.max()
else:
    peak_day = "N/A"
    peak_value = 0

st.write(f"💰 Average transaction value is **${avg_spend:.2f}**")
st.write(f"📦 Top revenue-generating product category: **{top_category}**")

st.write(f"🔥 Top 5 products contribute **{contribution_pct:.2f}%** of total revenue.")

if retention_rate > 50:
    st.success(f"🔁 High customer retention: **{retention_rate:.2f}%** (strong loyalty)")
else:
    st.warning(f"🔁 Customer retention is **{retention_rate:.2f}%** — improvement needed")

peak_day_str = peak_day.strftime("%d %b %Y") if peak_day != "N/A" else "N/A"
st.write(f"📅 Peak Sales Day: **{peak_day_str}** with revenue **${peak_value:,.2f}**.")

# Calculate High Value %
high_value_pct = 0
if 'filtered_cust_data' in locals() and 'Segment' in filtered_cust_data.columns:
    if len(filtered_cust_data) > 0:
        high_value_pct = (filtered_cust_data[filtered_cust_data['Segment'] == "High Value"].shape[0] / len(filtered_cust_data)) * 100
st.write(f"💎 High-value customers represent **{high_value_pct:.2f}%** of total customers.")

st.markdown("---")
st.caption("Built with Streamlit | Data Analytics Project by Jai")
