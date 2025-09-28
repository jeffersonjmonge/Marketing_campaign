"""
Interactive Marketing Campaign Analytics Dashboard

This Streamlit application provides an interactive dashboard for exploring
marketing campaign data, visualizing customer segments, and analyzing
campaign performance metrics.

Author: Jefferson Jimenez Monge
Date: 2024
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Marketing Campaign Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the marketing campaign data."""
    try:
        df = pd.read_csv('data/processed_marketing_campaign.csv')
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please ensure the data file is in the correct location.")
        return None

@st.cache_data
def preprocess_data(df):
    """Preprocess the data for analysis."""
    df_processed = df.copy()
    
    # Convert date column
    if 'Dt_Customer' in df_processed.columns:
        df_processed['Dt_Customer'] = pd.to_datetime(df_processed['Dt_Customer'])
    
    # Create additional features
    df_processed['Total_Spent'] = df_processed[['MntWines', 'MntFruits', 'MntMeatProducts', 
                                               'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']].sum(axis=1)
    df_processed['Total_Purchases'] = df_processed[['NumDealsPurchases', 'NumWebPurchases', 
                                                   'NumCatalogPurchases', 'NumStorePurchases']].sum(axis=1)
    df_processed['Total_Children'] = df_processed['Kidhome'] + df_processed['Teenhome']
    df_processed['Total_Campaigns_Accepted'] = df_processed[['AcceptedCmp1', 'AcceptedCmp2', 
                                                            'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5']].sum(axis=1)
    
    # Create age and income groups
    df_processed['Age_Group'] = pd.cut(df_processed['Age'], 
                                     bins=[0, 30, 45, 60, 100], 
                                     labels=['Young', 'Middle-aged', 'Senior', 'Elderly'])
    df_processed['Income_Group'] = pd.cut(df_processed['Income'], 
                                        bins=[0, 30000, 60000, 100000, float('inf')], 
                                        labels=['Low', 'Medium', 'High', 'Very High'])
    
    return df_processed

def create_customer_segments(df):
    """Create customer segments using K-means clustering."""
    # Select features for clustering
    clustering_features = ['Total_Spent', 'Total_Purchases', 'Income', 'Age', 'Total_Children']
    X = df[clustering_features].fillna(df[clustering_features].median())
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['Customer_Segment'] = kmeans.fit_predict(X_scaled)
    
    # Create segment labels
    segment_labels = {
        0: 'Budget Conscious',
        1: 'High Value',
        2: 'Frequent Buyers',
        3: 'Premium Customers'
    }
    df['Segment_Label'] = df['Customer_Segment'].map(segment_labels)
    
    return df

def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<h1 class="main-header">Marketing Campaign Analytics Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Preprocess data
    df = preprocess_data(df)
    
    # Sidebar
    st.sidebar.title("Dashboard Controls")
    
    # Filter options
    st.sidebar.subheader("Filters")
    
    # Age filter
    age_range = st.sidebar.slider(
        "Age Range",
        min_value=int(df['Age'].min()),
        max_value=int(df['Age'].max()),
        value=(int(df['Age'].min()), int(df['Age'].max()))
    )
    
    # Income filter
    income_range = st.sidebar.slider(
        "Income Range",
        min_value=int(df['Income'].min()),
        max_value=int(df['Income'].max()),
        value=(int(df['Income'].min()), int(df['Income'].max()))
    )
    
    # Education filter
    education_options = ['All'] + list(df['Education'].unique())
    selected_education = st.sidebar.selectbox("Education Level", education_options)
    
    # Marital status filter
    marital_options = ['All'] + list(df['Marital_Status'].unique())
    selected_marital = st.sidebar.selectbox("Marital Status", marital_options)
    
    # Apply filters
    filtered_df = df[
        (df['Age'] >= age_range[0]) & (df['Age'] <= age_range[1]) &
        (df['Income'] >= income_range[0]) & (df['Income'] <= income_range[1])
    ]
    
    if selected_education != 'All':
        filtered_df = filtered_df[filtered_df['Education'] == selected_education]
    
    if selected_marital != 'All':
        filtered_df = filtered_df[filtered_df['Marital_Status'] == selected_marital]
    
    # Create customer segments
    filtered_df = create_customer_segments(filtered_df)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Customer Segments", "Campaign Analysis", "Insights"])
    
    with tab1:
        st.header("Campaign Performance Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_customers = len(filtered_df)
            st.metric("Total Customers", f"{total_customers:,}")
        
        with col2:
            response_rate = filtered_df['Response'].mean() * 100
            st.metric("Response Rate", f"{response_rate:.1f}%")
        
        with col3:
            avg_spending = filtered_df['Total_Spent'].mean()
            st.metric("Avg Spending", f"${avg_spending:,.0f}")
        
        with col4:
            avg_income = filtered_df['Income'].mean()
            st.metric("Avg Income", f"${avg_income:,.0f}")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            fig_age = px.histogram(filtered_df, x='Age', nbins=20, 
                                 title="Age Distribution",
                                 color_discrete_sequence=['#1f77b4'])
            fig_age.update_layout(showlegend=False)
            st.plotly_chart(fig_age, use_container_width=True)
        
        with col2:
            # Income distribution
            fig_income = px.histogram(filtered_df, x='Income', nbins=20,
                                    title="Income Distribution",
                                    color_discrete_sequence=['#ff7f0e'])
            fig_income.update_layout(showlegend=False)
            st.plotly_chart(fig_income, use_container_width=True)
        
        # Spending by category
        spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 
                        'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
        spending_totals = filtered_df[spending_cols].sum().sort_values(ascending=False)
        
        fig_spending = px.bar(
            x=spending_totals.index,
            y=spending_totals.values,
            title="Total Spending by Product Category",
            labels={'x': 'Product Category', 'y': 'Total Amount Spent'},
            color=spending_totals.values,
            color_continuous_scale='viridis'
        )
        fig_spending.update_layout(showlegend=False)
        st.plotly_chart(fig_spending, use_container_width=True)
    
    with tab2:
        st.header("Customer Segmentation Analysis")
        
        # Segment distribution
        segment_counts = filtered_df['Segment_Label'].value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_segments = px.pie(
                values=segment_counts.values,
                names=segment_counts.index,
                title="Customer Segment Distribution"
            )
            st.plotly_chart(fig_segments, use_container_width=True)
        
        with col2:
            # Segment characteristics
            segment_stats = filtered_df.groupby('Segment_Label').agg({
                'Total_Spent': 'mean',
                'Total_Purchases': 'mean',
                'Income': 'mean',
                'Response': 'mean'
            }).round(2)
            
            st.subheader("Segment Characteristics")
            st.dataframe(segment_stats)
        
        # Segment comparison
        fig_comparison = px.box(
            filtered_df,
            x='Segment_Label',
            y='Total_Spent',
            title="Spending Distribution by Segment",
            color='Segment_Label'
        )
        st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Response rate by segment
        response_by_segment = filtered_df.groupby('Segment_Label')['Response'].mean() * 100
        
        fig_response = px.bar(
            x=response_by_segment.index,
            y=response_by_segment.values,
            title="Response Rate by Customer Segment",
            labels={'x': 'Customer Segment', 'y': 'Response Rate (%)'},
            color=response_by_segment.values,
            color_continuous_scale='RdYlGn'
        )
        st.plotly_chart(fig_response, use_container_width=True)
    
    with tab3:
        st.header("Campaign Performance Analysis")
        
        # Campaign acceptance rates
        campaign_cols = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5']
        campaign_rates = filtered_df[campaign_cols].mean() * 100
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_campaigns = px.bar(
                x=[f'Campaign {i+1}' for i in range(len(campaign_rates))],
                y=campaign_rates.values,
                title="Campaign Acceptance Rates",
                labels={'x': 'Campaign', 'y': 'Acceptance Rate (%)'},
                color=campaign_rates.values,
                color_continuous_scale='blues'
            )
            st.plotly_chart(fig_campaigns, use_container_width=True)
        
        with col2:
            # Channel performance
            channel_cols = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumDealsPurchases']
            channel_totals = filtered_df[channel_cols].sum()
            
            fig_channels = px.bar(
                x=[col.replace('Num', '').replace('Purchases', '') for col in channel_totals.index],
                y=channel_totals.values,
                title="Total Purchases by Channel",
                labels={'x': 'Channel', 'y': 'Total Purchases'},
                color=channel_totals.values,
                color_continuous_scale='greens'
            )
            st.plotly_chart(fig_channels, use_container_width=True)
        
        # Response rate by demographics
        col1, col2 = st.columns(2)
        
        with col1:
            # By income group
            response_by_income = filtered_df.groupby('Income_Group')['Response'].mean() * 100
            
            fig_income_response = px.bar(
                x=response_by_income.index,
                y=response_by_income.values,
                title="Response Rate by Income Group",
                labels={'x': 'Income Group', 'y': 'Response Rate (%)'},
                color=response_by_income.values,
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig_income_response, use_container_width=True)
        
        with col2:
            # By age group
            response_by_age = filtered_df.groupby('Age_Group')['Response'].mean() * 100
            
            fig_age_response = px.bar(
                x=response_by_age.index,
                y=response_by_age.values,
                title="Response Rate by Age Group",
                labels={'x': 'Age Group', 'y': 'Response Rate (%)'},
                color=response_by_age.values,
                color_continuous_scale='plasma'
            )
            st.plotly_chart(fig_age_response, use_container_width=True)
    
    with tab4:
        st.header("Key Insights and Recommendations")
        
        # Calculate key insights
        insights = []
        
        # Overall performance
        total_customers = len(filtered_df)
        total_responders = filtered_df['Response'].sum()
        response_rate = (total_responders / total_customers) * 100
        
        insights.append(f"**Overall Response Rate**: {response_rate:.1f}% ({total_responders:,} out of {total_customers:,} customers)")
        
        # Best performing segment
        best_segment = filtered_df.groupby('Segment_Label')['Response'].mean().idxmax()
        best_segment_rate = filtered_df.groupby('Segment_Label')['Response'].mean().max() * 100
        
        insights.append(f"**Best Performing Segment**: {best_segment} with {best_segment_rate:.1f}% response rate")
        
        # Most effective channel
        channel_cols = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumDealsPurchases']
        channel_effectiveness = {}
        for col in channel_cols:
            channel_users = filtered_df[filtered_df[col] > 0]
            if len(channel_users) > 0:
                channel_effectiveness[col.replace('Num', '').replace('Purchases', '')] = channel_users['Response'].mean() * 100
        
        best_channel = max(channel_effectiveness, key=channel_effectiveness.get)
        best_channel_rate = channel_effectiveness[best_channel]
        
        insights.append(f"**Most Effective Channel**: {best_channel} with {best_channel_rate:.1f}% response rate")
        
        # Revenue impact
        responders = filtered_df[filtered_df['Response'] == 1]
        non_responders = filtered_df[filtered_df['Response'] == 0]
        
        if len(responders) > 0 and len(non_responders) > 0:
            spending_difference = responders['Total_Spent'].mean() - non_responders['Total_Spent'].mean()
            insights.append(f"**Revenue Impact**: Responders spend ${spending_difference:,.0f} more on average")
        
        # Display insights
        st.subheader("Key Findings")
        for insight in insights:
            st.markdown(f"• {insight}")
        
        # Recommendations
        st.subheader("Strategic Recommendations")
        
        recommendations = [
            "**Target High-Value Segments**: Focus marketing efforts on the most responsive customer segments",
            "**Channel Optimization**: Allocate more budget to the most effective marketing channels",
            "**Personalization**: Use demographic and behavioral data to personalize campaign messaging",
            "**A/B Testing**: Implement systematic A/B testing to optimize campaign performance",
            "**Customer Retention**: Develop strategies to retain high-value customers identified through segmentation"
        ]
        
        for rec in recommendations:
            st.markdown(f"• {rec}")
        
        # Download filtered data
        st.subheader("Download Data")
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Filtered Data as CSV",
            data=csv,
            file_name="filtered_marketing_data.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()
