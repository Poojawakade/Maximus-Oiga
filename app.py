import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Business Growth Analyzer", layout="wide")

st.title("📊 Maximus Oiga Business Growth Analyzer")

# Upload File
uploaded_file = st.file_uploader("Upload Sales Dataset (CSV or Excel)", type=["csv", "xlsx"])

def analyze_data(df):
    st.subheader("📌 Dataset Preview")
    st.dataframe(df.head())

    # Convert Date
    df['Date'] = pd.to_datetime(df['Date'])

    # KPIs
    total_sales = df['Sales'].sum()
    total_profit = df['Profit'].sum()
    avg_growth = df['Growth_%'].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sales", f"₹ {round(total_sales,2)}")
    col2.metric("Total Profit", f"₹ {round(total_profit,2)}")
    col3.metric("Avg Growth %", f"{round(avg_growth,2)}%")

    # Sales Trend
    st.subheader("📈 Sales Trend")
    sales_trend = df.groupby('Date')['Sales'].sum()
    st.line_chart(sales_trend)

    # Growth Opportunities Filter
    st.subheader("🚀 Growth Opportunities")

    threshold = st.slider("Select Growth % Threshold", 0, 100, 20)

    growth_df = df[df['Growth_%'] > threshold]
    st.write(f"Showing records with Growth > {threshold}%")
    st.dataframe(growth_df)

    # Profit vs Loss
    st.subheader("💰 Profit vs Loss")

    profit_df = df.groupby('Category')['Profit'].sum()
    st.bar_chart(profit_df)

    # Prediction Model
    st.subheader("🤖 Sales Prediction")

    df['Date_Ordinal'] = df['Date'].map(pd.Timestamp.toordinal)

    X = df[['Date_Ordinal']]
    y = df['Sales']

    model = LinearRegression()
    model.fit(X, y)

    future_days = np.array([df['Date_Ordinal'].max() + i for i in range(1, 31)]).reshape(-1, 1)
    predictions = model.predict(future_days)

    st.write("Next 30 Days Sales Prediction")

    fig, ax = plt.subplots()
    ax.plot(range(len(predictions)), predictions)
    st.pyplot(fig)

    # Business Suggestions
    st.subheader("💡 Business Insights")

    if avg_growth < 10:
        st.warning("⚠️ Growth is low. Focus on marketing and customer acquisition.")

    if total_profit < 0:
        st.error("🚨 Business is in loss. Reduce costs and optimize pricing.")

    top_category = df.groupby('Category')['Sales'].sum().idxmax()
    st.success(f"🔥 Focus more on '{top_category}' category for growth.")

if uploaded_file:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    analyze_data(df)

else:
    st.info("👆 Upload a dataset to start analysis")