import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from recommender import RecommenderSystem
import time

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="InstaRec | Professional Portfolio",
    page_icon="🧪",
    layout="wide",
)

# --- PREMIUM STYLING ---
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;700&display=swap" rel="stylesheet">

<style>
    * { font-family: 'Outfit', sans-serif; }
    .main { background-color: #0b0d11; color: #e0e0e0; }
    
    /* Custom Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.01));
        padding: 25px;
        border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.1);
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    
    /* Product Cards */
    .product-card {
        background: rgba(255, 255, 255, 0.03);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #6366f1;
        margin-bottom: 1rem;
        transition: transform 0.2s;
    }
    .product-card:hover {
        transform: translateY(-5px);
        background: rgba(255, 255, 255, 0.06);
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #6366f1, #a855f7);
        color: white;
        border: none;
        padding: 0.6rem;
        border-radius: 8px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_engine():
    rec = RecommenderSystem()
    rec.load_data()
    rec.prepare_content_based()
    return rec

# --- INIT ---
engine = load_engine()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3081/3081840.png", width=80)
    st.title("InstaRec Engine")
    st.markdown("`v2.0.0-Stable` • Portfolio Edition")
    st.divider()
    page = st.radio("Navigation", ["🔬 Executive Summary", "🎯 Content Discovery", "📚 Methodology"])
    st.divider()
    if st.button("🔄 Refresh Data Engine"):
        st.cache_resource.clear()
        st.rerun()
    st.caption("Developed as a Professional Recommender System Showcase.")

# --- PAGE: EXECUTIVE SUMMARY ---
if page == "🔬 Executive Summary":
    st.title("🛒 Instacart Market Insights")
    st.markdown("An end-to-end data science project utilizing the Instacart Market Basket dataset to predict consumer behavior.")
    
    st.divider()
    
    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><h3>49.7K</h3><p>Unique Products</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><h3>131K</h3><p>Active Users</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><h3>21</h3><p>Departments</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><h3>3.4M</h3><p>Transactions</p></div>', unsafe_allow_html=True)

    st.markdown("### 📈 Purchase Patterns")
    colA, colB = st.columns(2)
    
    with colA:
        # Time of day analysis
        st.markdown("#### Busiest Shopping Hours")
        hour_data = engine.orders.groupby('order_hour_of_day').size().reset_index(name='count')
        fig = px.line(hour_data, x='order_hour_of_day', y='count', 
                     labels={'order_hour_of_day': 'Hour (24h)', 'count': 'Orders'},
                     template="plotly_dark", color_discrete_sequence=['#6366f1'])
        fig.update_traces(fill='tozeroy')
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown("#### Weekly Demand Distribution")
        dow_data = engine.orders.groupby('order_dow').size().reset_index(name='count')
        dow_map = {0: 'Sun', 1: 'Mon', 2: 'Tue', 3: 'Wed', 4: 'Thu', 5: 'Fri', 6: 'Sat'}
        dow_data['day'] = dow_data['order_dow'].map(dow_map)
        fig = px.bar(dow_data, x='day', y='count', color='count',
                    color_continuous_scale='Sunsetdark', template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🔥 Top Products by Department")
    dept_pivot = engine.final_df.groupby(['department', 'product_name']).size().reset_index(name='sales')
    top_per_dept = dept_pivot.sort_values(['department', 'sales'], ascending=[True, False]).groupby('department').head(1)
    
    fig = px.treemap(top_per_dept, path=['department', 'product_name'], values='sales',
                     color='sales', color_continuous_scale='RdPu', template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

# --- PAGE: CONTENT DISCOVERY ---
elif page == "🎯 Content Discovery":
    st.markdown("### 🔍 Search & Discover")
    st.markdown("Enter a food, beverage, or brand below. We will find matching products and rank them by global user 'votes'.")
    
    search_query = st.text_input("✨ Search Recommender:", placeholder="Start typing... (e.g., 'bn', 'app', 'sod')")
    
    if search_query:
        # Get live suggestions (Autodetect identities like 'bn' -> 'Banana')
        suggestions = engine.get_typeahead_suggestions(search_query)
        
        if not suggestions.empty:
            st.markdown(f"**Identities Detected for '{search_query}':**")
            
            # Use a selectbox that updates dynamically based on the typeahead
            selected_from_search = st.selectbox("Did you mean one of these?", 
                                                options=suggestions['product_name'].tolist(),
                                                format_func=lambda x: f"🔍 {x} ({int(suggestions[suggestions['product_name']==x]['user_purchase_per_item'].iloc[0]):,} votes)")
            
            top_n = st.slider("Number of recommendations for this identity", 5, 20, 10)
            
            if st.button("Generate Smart Recs ✨"):
                if 'recs' in st.session_state:
                    del st.session_state.recs
                
                with st.spinner(f"Analyzing structure of {selected_from_search}..."):
                    recs = engine.get_content_recommendations(selected_from_search, top_n=top_n)
                    if recs is not None:
                        st.session_state.recs = recs
                        st.session_state.target_name = selected_from_search
                    else:
                        st.error("Error generating recommendations.")
        else:
            st.warning(f"No products detected for '{search_query}'.")
    else:
        st.info("💡 Type a keyword like 'Beverage' or 'Fruits' above to start discovering.")

    with st.container():
        if 'recs' in st.session_state:
            st.divider()
            st.markdown(f"#### 🚀 Similar Identities based on '{st.session_state.target_name}'")
            recs_data = st.session_state.recs.copy()
            recs_list = recs_data.reset_index(drop=True)
            cols = st.columns(2)
            for i, row in recs_list.iterrows():
                # Safety check for column existence in case of stale cache
                purchases = int(row['user_purchase_per_item']) if 'user_purchase_per_item' in row else 0
                
                with cols[i % 2]:
                    st.markdown(f"""
                    <div class="product-card">
                        <span style="float:right; color:#a855f7; font-weight:bold;">{row['similarity_score']:.1%} Match</span>
                        <h4 style="margin:0;">{row['product_name']}</h4>
                        <p style="margin:5px 0 0 0; font-size:0.9rem; opacity:0.8;">
                            <b>Category:</b> {row['department']} &nbsp;|&nbsp; <b>Aisle:</b> {row['aisle']}
                        </p>
                        <p style="margin:5px 0 0 0; font-size:0.85rem; color:#10b981;">
                            👤 <b>{purchases:,} Total Purchases</b> by Users
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("👈 Select a product and click generate to see the NLP engine in action.")

# --- PAGE: METHODOLOGY ---
elif page == "📚 Methodology":
    st.title("📚 Technical Architecture")
    
    st.markdown("""
    ### 1. The Content-Based Engine
    The core of this system uses **Vector Space Modeling**. 
    *   **TF-IDF Vectorization**: We convert textual metadata (Aisles and Departments) into numerical vectors. This ensures that frequent but less informative words (like "and" or "the") are penalized, while specific category keywords are prioritized.
    *   **Cosine Similarity**: We measure the angular distance between vectors. A smaller angle indicates higher relevance.
    
    ### 2. Data Persistence
    *   Optimized `.pkl` exports for model attributes.
    *   Memory-mapped CSV reading for high-speed EDA.
    
    ### 3. Tech Stack
    *   **Engine**: Python, Scikit-Learn, Pandas.
    *   **UI**: Streamlit (Glassmorphism design).
    *   **Visualization**: Plotly Interactive Suite.
    """)
    
    st.markdown("### 🧬 Mathematical Foundation")
    st.latex(r'''
    \text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}
    ''')
    st.caption("Formula used to calculate similarity scores between product vectors.")

st.sidebar.markdown("---")
st.sidebar.markdown("© 2025 Data Scientist Portfolio • version 2.0")
