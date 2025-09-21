import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

income_order = [
    '$1-$499 ($1-$25,999)',
    '$1-$499 ($1-$25,999)',
    '$1-$499 ($1-$25,999)',
    '$1-$499 ($1-$25,999)',
    '$500-$999 ($26,000-$51,999)',
    '$500-$999 ($26,000-$51,999)',
    '$500-$999 ($26,000-$51,999)',
    '$1,000-$1,749 ($52,000-$90,999)',
    '$1,000-$1,749 ($52,000-$90,999)',
    '$1,000-$1,749 ($52,000-$90,999)',
    '$1,750-$1,999 ($91,000-$103,999)',
    '$2,000-$2,499 ($104,000-$129,999)',
    '$2,500-$2,999 ($130,000-$155,999)',
    '$3,000-$3,499 ($156,000-$181,999)',
    '$3,500-$3,999 ($182,000-$207,999)',
    '$4,000-$4,999 ($208,000-$259,999)',
    '$4,000-$4,999 ($208,000-$259,999)',
    '$5,000 or more ($260,000 or more)',
    '$5,000 or more ($260,000 or more)',
    '$5,000 or more ($260,000 or more)'
]

# Configure the page
st.set_page_config(
    page_title="Bikeability Dashboard",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🚴 Bikeability Dashboard")
st.markdown("Interactive visualization of bike trip share data across Melbourne's Local Government Areas")

@st.cache_data
def load_data():
    """Load and prepare the bike share data"""
    try:
        # Try relative path first, then absolute path
        try:
            df = pd.read_csv('output/bike_share_by_income_vehs_bikes.csv')
        except FileNotFoundError:
            df = pd.read_csv('../../output/bike_share_by_income_vehs_bikes.csv')
        
        # Create short LGA names for better visualization
        df['lga_short'] = df['hh_homelga'].str.replace(r'\s*\([CS]\)', '', regex=True)
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Load data
df = load_data()

if df is not None:
    # Sidebar filters
    st.sidebar.header("Filters")
    
    # LGA filter
    selected_lgas = st.sidebar.multiselect(
        "Select Local Government Areas:",
        options=sorted(df['lga_short'].unique()),
        default=sorted(df['lga_short'].unique())
    )
    
    # Vehicle group filter
    selected_vehicles = st.sidebar.multiselect(
        "Number of Vehicles:",
        options=sorted(df['hh_totalvehs_group'].unique()),
        default=sorted(df['hh_totalvehs_group'].unique())
    )
    
    # Bicycle group filter
    selected_bikes = st.sidebar.multiselect(
        "Number of Bicycles:",
        options=sorted(df['hh_totalbikes_group'].unique()),
        default=sorted(df['hh_totalbikes_group'].unique())
    )
    
    # Filter data based on selections
    filtered_df = df[
        (df['lga_short'].isin(selected_lgas)) &
        (df['hh_totalvehs_group'].isin(selected_vehicles)) &
        (df['hh_totalbikes_group'].isin(selected_bikes))
    ]
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_trips = filtered_df['total_trips'].sum()
        st.metric("Total Trips", f"{total_trips:,.0f}")
    
    with col2:
        total_bike_trips = filtered_df['bike_trips'].sum()
        st.metric("Bicycle Trips", f"{total_bike_trips:,.0f}")
    
    with col3:
        overall_bike_share = total_bike_trips / total_trips if total_trips > 0 else 0
        st.metric("Overall Bicycle Share", f"{overall_bike_share:.2%}")
    
    with col4:
        num_areas = len(selected_lgas)
        st.metric("Areas Selected", num_areas)
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "By Income", "By Vehicle/Bicycle Ownership", "Detailed Analysis"])
    
    with tab1:
        st.header("Bicycle Trip Share Overview")
        
        # Aggregate by LGA
        lga_summary = filtered_df.groupby('lga_short').agg({
            'total_trips': 'sum',
            'bike_trips': 'sum'
        }).reset_index()
        lga_summary['bike_share'] = lga_summary['bike_trips'] / lga_summary['total_trips']
        lga_summary = lga_summary.sort_values('bike_share', ascending=True)
        
        # Horizontal bar chart for LGA bike share
        fig_lga = px.bar(
            lga_summary, 
            x='bike_share', 
            y='lga_short',
            title="Bicycle Trip Share by Local Government Area",
            labels={'bike_share': 'Bicycle Trip Share (%)', 'lga_short': 'Local Government Area'},
            orientation='h'
        )
        fig_lga.update_layout(height=400 + len(lga_summary) * 20)
        fig_lga.update_traces(hovertemplate='<b>%{y}</b><br>Bicycle Share: %{x:.2%}<extra></extra>')
        st.plotly_chart(fig_lga, width='stretch')
        
        # Trip volume scatter plot
        fig_scatter = px.scatter(
            lga_summary,
            x='total_trips',
            y='bike_share',
            size='bike_trips',
            hover_name='lga_short',
            title="Bicycle Share vs Total Trip Volume",
            labels={
                'total_trips': 'Total Trips',
                'bike_share': 'Bicycle Trip Share (%)',
                'bike_trips': 'Bicycle Trips'
            }
        )
        fig_scatter.update_traces(hovertemplate='<b>%{hovertext}</b><br>Total Trips: %{x:,.0f}<br>Bicycle Share: %{y:.2%}<br>Bicycle Trips: %{marker.size:,.0f}<extra></extra>')
        st.plotly_chart(fig_scatter, width='stretch')
    
    with tab2:
        st.header("Analysis by Income Groups")
        
        # Income analysis
        income_summary = filtered_df.groupby('hh_hhinc_group').agg({
            'total_trips': 'sum',
            'bike_trips': 'sum'
        }).reset_index()
        income_summary['bike_share'] = income_summary['bike_trips'] / income_summary['total_trips']
        
        # Sort by income order
        income_summary['income_order'] = income_summary['hh_hhinc_group'].apply(
            lambda x: income_order.index(x) if x in income_order else len(income_order)
        )
        income_summary = income_summary.sort_values('income_order')
        
        # Clean income group labels for better display
        income_summary['income_clean'] = income_summary['hh_hhinc_group'].str.replace(r'\$.*?\(|\)', '', regex=True).str.strip()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.text("The bar chart shows the bike trip share within each income group.")
            # Bar chart for income groups
            # Create ordered category list for proper x-axis ordering
            income_clean_order = []
            for income in income_order:
                clean_income = income.split('(')[0].strip()
                if clean_income in income_summary['income_clean'].values:
                    income_clean_order.append(clean_income)
            
            fig_income = px.bar(
                income_summary,
                x='income_clean',
                y='bike_share',
                title="Bicycle Mode Share by Income Group",
                labels={'bike_share': 'Bicycle Mode Share (%)', 'income_clean': 'Annual Income Group'},
                category_orders={'income_clean': income_clean_order}
            )
            fig_income.update_layout(xaxis_tickangle=-45)
            fig_income.update_traces(hovertemplate='<b>%{x}</b><br>Bicycle Mode Share: %{y:.2%}<extra></extra>')
            st.plotly_chart(fig_income, width='stretch')
        
        with col2:
            st.text("The chart represents the proportion of all bike trips made by different income groups.")
            # Pie chart for trip distribution by income
            fig_contrib = px.bar(
                income_summary,
                x='income_clean',
                y='bike_trips',
                title="Total Bicycle Trips by Income Group",
                labels={'bike_trips': 'Bicycle Trips', 'income_clean': 'Annual Income Group'},
                color_discrete_sequence=['green']
            )
            st.plotly_chart(fig_contrib, width='stretch')
    with tab3:
        st.header("Vehicle and Bicycle Ownership Analysis")
        
        # Create a cross-tabulation
        ownership_summary = filtered_df.groupby(['hh_totalvehs_group', 'hh_totalbikes_group']).agg({
            'total_trips': 'sum',
            'bike_trips': 'sum'
        }).reset_index()
        ownership_summary['bike_share'] = ownership_summary['bike_trips'] / ownership_summary['total_trips']
        
        # Create seaborn heatmap using the simple approach
        df_heatmap = ownership_summary.pivot_table(
            values='bike_share',
            index='hh_totalbikes_group',
            columns='hh_totalvehs_group',
            aggfunc=np.mean
        )
    
        # Create the heatmap using seaborn
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(df_heatmap, annot=True, fmt='.1%', cmap='viridis', ax=ax, annot_kws={'size': 8}, cbar=False)
        ax.set_title('Bicycle Trip Share Heatmap: Bicycles vs Vehicles Ownership', fontsize=8)
        ax.set_xlabel('Number of Vehicles', fontsize=7)
        ax.set_ylabel('Number of Bicycles', fontsize=7)
        ax.tick_params(labelsize=8)
        ax.invert_yaxis()  # Invert the y-axis

        # Display the matplotlib figure in streamlit
        st.pyplot(fig, use_container_width=False)
        plt.close()  # Close the figure to free memory
        # Grouped bar chart
        # remove 0 bike ownership from the grouped bar chart
        ownership_summary = ownership_summary[ownership_summary['hh_totalbikes_group'] != '0']
        fig_grouped = px.bar(
            ownership_summary,
            x='hh_totalvehs_group',
            y='bike_share',
            color='hh_totalbikes_group',
            barmode='group',
            title="Bicycle Share by Vehicle and Bicycle Ownership",
            labels={
                'hh_totalvehs_group': 'Number of Vehicles',
                'bike_share': 'Bicycle Trip Share (%)',
                'hh_totalbikes_group': 'Number of Bicycles'
            }
        )
        fig_grouped.update_xaxes(type='category')
        st.plotly_chart(fig_grouped, width='stretch')
    
    with tab4:
        st.header("Detailed Data Analysis")
        
        # Interactive data table
        st.subheader("Data Table")
        
        # Prepare display dataframe
        display_df = filtered_df[[
            'lga_short', 'hh_totalvehs_group', 'hh_totalbikes_group', 
            'hh_hhinc_group', 'total_trips', 'bike_trips', 'bike_trip_share'
        ]].copy()
        
        # Clean income group labels for display
        display_df['income_clean'] = display_df['hh_hhinc_group'].str.split('(').str[0].str.strip()
        
        display_df = display_df[[
            'lga_short', 'hh_totalvehs_group', 'hh_totalbikes_group', 
            'income_clean', 'total_trips', 'bike_trips', 'bike_trip_share'
        ]]
        
        display_df.columns = [
            'LGA', 'Vehicles', 'Bicycles', 'Income Group', 
            'Total Trips', 'Bicycle Trips', 'Bicycle Share %'
        ]
        
        # Format the bike share as percentage
        display_df['Bicycle Share %'] = (display_df['Bicycle Share %'] * 100).round(2)
        
        st.dataframe(
            display_df,
            width='stretch',
            hide_index=True
        )
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download filtered data as CSV",
            data=csv,
            file_name='filtered_bike_data.csv',
            mime='text/csv'
        )
        
        # Statistical summary
        st.subheader("Statistical Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Bicycle Trip Share Statistics:**")
            bike_share_stats = filtered_df['bike_trip_share'].describe()
            st.write(bike_share_stats)
        
        with col2:
            st.write("**Top 10 Areas by Bicycle Share:**")
            top_areas = filtered_df.nlargest(10, 'bike_trip_share')[
                ['lga_short', 'hh_totalvehs_group', 'hh_totalbikes_group', 'bike_trip_share']
            ]
            top_areas['bike_trip_share'] = (top_areas['bike_trip_share'] * 100).round(2)
            st.dataframe(top_areas, width='stretch', hide_index=True)

else:
    st.error("Could not load the data. Please make sure the CSV file exists in the output directory.")
    
# Footer
st.markdown("---")
st.markdown("Data source: Vista 2023-2024 household travel survey")