import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px

# --- Configuration and File Name ---
DATA_FILE = "22070521075_CA1_EDA_RawDataset.csv"

# --- 1. Import/Load Dataset, Data Cleaning & Preprocessing (Cached for Performance) ---

@st.cache_data
def load_and_preprocess_data(file_path):
    """Loads, cleans, and aggregates the crime data."""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: Dataset file '{file_path}' not found. Please ensure the file is in the same directory.")
        return pd.DataFrame(), pd.DataFrame()

    # 1. Cleaning: Impute NaN in 'kidnapping_for_ransom' with 0
    df['kidnapping_for_ransom'] = df['kidnapping_for_ransom'].fillna(0)

    # Identify all crime columns (from index 7 onwards)
    crime_cols = df.columns[7:].tolist()

    # 2. Preprocessing: Convert all crime columns to integer type
    for col in crime_cols:
        # Robustly convert to numeric, fill any new NaNs (e.g., from non-numeric strings) with 0, and convert to int64
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(np.int64)

    # 3. Feature Engineering: Create high-level crime categories
    
    women_centric_cols = [
        'murder_with_rape_gang_rape', 'dowry_deaths', 'abetment_to_suicide_of_women',
        'acid_attack', 'attempt_to_acid_attack', 'cruelty_by_husband_or_his_relatives',
        'rape_women_above_18', 'attempt_to_commit_rape_above_18',
        'assault_on_womenabove_18', 'insult_to_the_modesty_of_women_above_18',
        'dowry_prohibition', 'protection_of_women_from_domestic_violence',
        'indecent_representation_of_women'
    ]

    child_centric_cols = [
        'kidnp_and_abductn_of_girls_below_18_for_marrg', 'procuration_of_minor_girls',
        'selling_of_minor_girls', 'buying_of_minor_girls', 'rape_girls_below_18',
        'attempt_to_commit_rape_girls_below_18', 'assault_on_women_below_18',
        'insult_to_the_modesty_of_women_below_18', 'child_rape',
        'sexual_assault_of_children', 'child_sexual_harassment',
        'use_of_child_for_pornography', 'offences_of_pocso_act',
        'pocso_act_unnatural_offences'
    ]
    
    df['total_crime'] = df[crime_cols].sum(axis=1)
    df['women_centric_crime'] = df[women_centric_cols].sum(axis=1)
    df['child_centric_crime'] = df[child_centric_cols].sum(axis=1)
    df['general_crime'] = df['total_crime'] - (df['women_centric_crime'] + df['child_centric_crime'])


    # --- FIX for ValueError: cannot insert state_name, already exists ---
    # Define columns to exclude from the aggregation dictionary (grouping keys and identifiers)
    exclude_cols = ['id', 'state_code', 'district_code', 'district_name', 'registration_circles', 'year', 'state_name']
    
    # Create the aggregation dictionary: sum all numeric columns that are NOT grouping keys
    cols_to_sum = [col for col in df.columns if col not in exclude_cols]
    agg_dict = {col: 'sum' for col in cols_to_sum}

    # Aggregate data to State-Year level
    df_agg = df.groupby(['year', 'state_name']).agg(agg_dict).reset_index()

    # Create a simplified major category DF for overall category distribution
    df_major_categories = df_agg[['year', 'state_name', 'women_centric_crime', 'child_centric_crime', 'general_crime']].copy()
    
    return df_agg, df_major_categories

# --- 4. ML & Clustering Function (K-Means) ---

def perform_clustering(df, n_clusters=4):
    """
    Performs K-Means clustering on states for the latest year based on
    Women-Centric, Child-Centric, and General Crime volumes.
    """
    latest_year = df['year'].max()
    df_latest = df[df['year'] == latest_year].copy()
    
    if df_latest.empty:
        st.warning("No data for the latest year to perform clustering.")
        return df_latest, pd.DataFrame()

    # Features for clustering (normalized crime categories)
    features = ['women_centric_crime', 'child_centric_crime', 'general_crime']
    
    # 1. Normalize data
    X = df_latest[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Perform K-Means
    if n_clusters > len(df_latest):
        n_clusters = len(df_latest)
    
    if n_clusters < 2:
        st.warning("Cannot perform clustering with less than 2 clusters.")
        return df_latest, pd.DataFrame()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_latest['cluster'] = kmeans.fit_predict(X_scaled)
    
    # Calculate cluster means for interpretation
    cluster_summary = df_latest.groupby('cluster')[features].mean().reset_index()
    
    return df_latest, cluster_summary

# --- Streamlit Dashboard Main Function ---

def main():
    st.set_page_config(layout="wide", page_title="India Crime Analysis Dashboard")

    st.title("🚨 India Crime Data Analysis Dashboard")
    st.caption("Interactive Visual Reports for State-Level Decision Making")

    df_agg, df_major_categories = load_and_preprocess_data(DATA_FILE)

    if df_agg.empty:
        return

    st.sidebar.title("Configuration & Filters")

    # Filter by Year
    all_years = sorted(df_agg['year'].unique())
    selected_year = st.sidebar.select_slider(
        'Select Year for Static Views',
        options=all_years,
        value=all_years[-1] # Default to the latest year
    )

    df_year = df_agg[df_agg['year'] == selected_year]
    
    # --- Data Overview Section ---
    st.sidebar.markdown("---")
    st.sidebar.header("Data Overview")
    if st.sidebar.checkbox('Show Raw Data & Cleaning Details'):
        st.subheader("Data Cleaning & Preprocessing Summary")
        st.write("Data loaded, NaNs in `kidnapping_for_ransom` imputed with 0, and all crime columns converted to integer type.")
        st.write(f"Showing aggregated data (State-Year level, Max Year: {df_agg['year'].max()}):")
        st.dataframe(df_agg.head())
        st.info(f"Total rows in aggregated data: {len(df_agg)} (Number of State-Year Combinations)")
        
    st.markdown("---")

    # --- 3. Exploratory Data Analysis (EDA) ---
    
    st.header("1. Exploratory Data Analysis (EDA)")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader(f"Total Crime by State (Year: {selected_year})")
        
        # Altair Bar Chart: Total Crime by State
        df_sorted = df_year.sort_values('total_crime', ascending=False).head(15)
        bar_chart = alt.Chart(df_sorted).mark_bar().encode(
            x=alt.X('total_crime', title='Total Registered Crimes'),
            y=alt.Y('state_name', sort='-x', title='State/UT'),
            tooltip=['state_name', alt.Tooltip('total_crime', format=',')]
        ).properties(
            title=f"Top 15 States by Total Crime ({selected_year})"
        ).interactive()
        st.altair_chart(bar_chart, use_container_width=True)

    with col2:
        st.subheader("Major Crime Category Distribution")
        
        # Prepare data for Pie Chart (Current Year)
        df_categories_sum = df_major_categories[df_major_categories['year'] == selected_year][['women_centric_crime', 'child_centric_crime', 'general_crime']].sum().reset_index()
        df_categories_sum.columns = ['Category', 'Total_Count']
        df_categories_sum['Category'] = df_categories_sum['Category'].str.replace('_crime', '').str.replace('_', ' ').str.title()
        
        # Plotly Pie Chart
        fig_pie = px.pie(
            df_categories_sum, 
            values='Total_Count', 
            names='Category', 
            title=f'Proportion of Major Crime Types ({selected_year})',
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        st.plotly_chart(fig_pie, use_container_width=True)


    st.subheader("Crime Trend Over Years (Selected Crime Type)")
    
    # Trend line chart (Interactive selection)
    crime_selection = st.selectbox(
        'Select Crime Type to View Trend:',
        options=['total_crime', 'women_centric_crime', 'child_centric_crime', 'cruelty_by_husband_or_his_relatives', 'rape_women_above_18']
    )
    
    # Create the chart
    trend_chart = alt.Chart(df_agg).mark_line(point=True).encode(
        x=alt.X('year:O', title='Year'),
        y=alt.Y(crime_selection, title=crime_selection.replace('_', ' ').title()),
        color=alt.Color('state_name', legend=None),
        tooltip=['year', 'state_name', alt.Tooltip(crime_selection, format=',')]
    ).properties(
        title=f"Trend of {crime_selection.replace('_', ' ').title()} across States"
    ).interactive(bind_y=False)
    
    st.altair_chart(trend_chart, use_container_width=True)


    st.markdown("---")

    # --- 4. ML & Clustering (Customer Segmentation) ---

    st.header("2. ML & Clustering: State Crime Profiling")
    st.write("This section uses **K-Means clustering** on the latest year's crime data to group states with similar crime profiles, aiding in targeted policy decisions.")
    
    # Sidebar control for K
    st.sidebar.markdown("---")
    st.sidebar.header("Clustering Parameters")
    n_clusters = st.sidebar.slider("Select Number of Clusters (K):", min_value=2, max_value=8, value=4, step=1)
    
    # Perform Clustering
    df_clustered, cluster_summary = perform_clustering(df_agg, n_clusters=n_clusters)
    
    if not df_clustered.empty:
        # Plotting the clusters
        st.subheader(f"Crime Profile Clusters (Latest Year: {df_clustered['year'].max()})")
        
        # Scatter Plot 
        fig_scatter = px.scatter(
            df_clustered,
            x='women_centric_crime',
            y='child_centric_crime',
            size='total_crime',  # Size of marker based on total crime
            color='cluster',
            hover_name='state_name',
            title='State Clustering based on Women-Centric vs. Child-Centric Crime',
            color_continuous_scale=px.colors.qualitative.Bold,
            height=500
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Cluster Summary Table
        st.subheader("Cluster Profile Summary (Average Crime Counts)")
        st.info("Clusters with higher mean values represent states that are statistically similar in crime volume for the specific categories.")
        st.dataframe(
            cluster_summary.style.background_gradient(cmap='YlOrRd').format(precision=0), 
            use_container_width=True
        )

    st.markdown("---")

    # --- 5. Decision-Making Summary ---
    st.header("3. 💡 Decision-Making Summary & Insights")
    st.write("The clusters identified above provide a framework for **targeted policy interventions**:")
    
    if not df_clustered.empty:
        st.markdown(
            """
            - **Identify High-Risk Clusters:** Look for clusters with the highest average values across all crime categories (e.g., Cluster 0 in the table). These states require **comprehensive, centralized support** including increased funding and fast-track systems.
            
            - **Targeted Resource Allocation:**
                - **Cluster A (High Women-Centric, Low Child-Centric):** Policy focus should be on dowry prohibition enforcement, domestic violence support, and women's safety measures.
                - **Cluster B (High Child-Centric, Low Women-Centric):** Policy focus should be on **POCSO Act** awareness, school-based safety programs, and dedicated child protection units.

            - **Strategic Prevention:** For states in low-volume clusters, the focus should shift to **proactive policing**, public awareness campaigns, and **maintaining existing law and order** to prevent spikes.
            """
        )

# Run the Streamlit app
if __name__ == '__main__':
    main()