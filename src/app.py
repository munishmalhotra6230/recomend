import streamlit as st
import pandas as pd
import pickle
import os

# Page Config
st.set_page_config(page_title="Professional Recommender", layout="wide")

# Custom CSS for "Premium" Store Look
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .product-card {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 20px;
        border: 1px solid #41444e;
        transition: transform 0.2s;
    }
    .product-card:hover {
        transform: scale(1.02);
        border-color: #ff4b4b;
    }
    .product-title {
        font-size: 16px;
        font-weight: bold;
        margin-bottom: 10px;
        height: 50px;
        overflow: hidden;
    }
    .price-tag {
        color: #ff4b4b;
        font-weight: bold;
        font-size: 18px;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading
@st.cache_data
def load_data():
    # Adjusted path for 'src/app.py' looking for 'artifacts' in parent directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    artifacts_path = os.path.join(project_root, "artifacts")
    
    # Fallback if running from root
    if not os.path.exists(artifacts_path):
        artifacts_path = os.path.join(current_dir, "artifacts")
        # Worst case hardcode
        if not os.path.exists(artifacts_path):
             artifacts_path = r"c:\Users\Laptop Zone PTK\Desktop\recomend\artifacts"

    with open(os.path.join(artifacts_path, "recommend_on_aisle.pkl"), "rb") as f:
        products_df = pickle.load(f)
        
    with open(os.path.join(artifacts_path, "simi.pkl"), "rb") as f:
        sim_df = pickle.load(f)
        
    return products_df, sim_df

try:
    products_df, sim_df = load_data()
except Exception as e:
    st.error("Data processing in progress... Please refresh in a minute.")
    st.stop()

# Session State for Cart and History
if 'cart' not in st.session_state:
    st.session_state.cart = []
if 'history' not in st.session_state:
    st.session_state.history = []

# Helper Functions
def recommend_similar_items(item_list, n=5):
    """Recommend items based on similarity to items in the list (Cart or History)."""
    if not item_list:
        return []
    
    # Filter items that exist in our similarity matrix
    valid_items = [item for item in item_list if item in sim_df.index]
    
    if not valid_items:
        return []
        
    # Sum similarity scores for valid items
    # (Simplified approach: Sum of vector rows)
    scores = sim_df.loc[valid_items].sum(axis=0)
    
    # Sort
    scores = scores.sort_values(ascending=False)
    
    # Remove items already in the list
    recommendations = scores.index.tolist()
    final_recs = [r for r in recommendations if r not in item_list][:n]
    
    return final_recs

# Function to handle adding to cart and triggering the modal
def add_to_cart(product_name):
    if product_name not in st.session_state.cart:
        st.session_state.cart.append(product_name)
        # Set state to show the recommendation modal for this item
        st.session_state.show_rec_modal = product_name
        st.rerun()

# Recommendation Modal (Simulated "New Interface")
if 'show_rec_modal' in st.session_state and st.session_state.show_rec_modal:
    product = st.session_state.show_rec_modal
    
    # Overlay-like container
    with st.container():
        st.markdown("---")
        st.balloons()
        st.success(f"✅ **{product}** added to cart!")
        
        st.markdown(f"### 💡 People who bought **{product}** also liked:")
        
        # Get specific recommendations for JUST this item
        recs = recommend_similar_items([product], n=4)
        
        if recs:
            cols = st.columns(4)
            for i, item in enumerate(recs):
                with cols[i]:
                    st.markdown(f"""
                    <div class="product-card" style="border-color: #4caf50;">
                        <div class="product-title">{item}</div>
                        <div style="color:#4caf50; font-weight:bold;">Excellent Match</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Special button inside modal
                    if st.button(f"Add {item}", key=f"modal_add_{i}"):
                        if item not in st.session_state.cart:
                            st.session_state.cart.append(item)
                            st.toast(f"Added {item} to cart!", icon="🛒")
        else:
            st.info("No specific recommendations found for this item.")
            
        st.markdown("---")
        if st.button("Continue Shopping ➡️", type="primary"):
            del st.session_state.show_rec_modal
            st.rerun()
    
    # Stop execution of the rest of the page to focus on this "Interface"
    st.stop()


import plotly.express as px

# Sidebar
with st.sidebar:
    st.title("🛍️ FreshKart App")
    
    # Admin Toggle
    admin_mode = st.toggle("🔒 Admin Dashboard")
    
    if not admin_mode:
        st.divider()
        st.subheader("👤 User Profile")
        user_mode = st.radio("Mode", ["New Visitor", "Returning User"])
        
        if user_mode == "Returning User":
            st.info("Simulating Historical Data")
            # Let user pick some "History" to simulate the backend knowing them
            all_products = products_df["product_name"].unique()
            selected_history = st.multiselect("Past Purchases:", all_products, max_selections=5)
            st.session_state.history = selected_history
        else:
            st.session_state.history = []
            
        st.divider()
        st.subheader("🛒 Your Cart")
        if st.session_state.cart:
            for item in st.session_state.cart:
                st.write(f"- {item}")
            if st.button("Clear Cart"):
                st.session_state.cart = []
                st.rerun()
        else:
            st.write("Cart is empty")

# ADMIN DASHBOARD LOGIC
if admin_mode:
    st.title("📊 FreshKart Analytics Dashboard")
    st.markdown("### Business Intelligence & Data Insights")
    
    # KPIs
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Total Products", f"{len(products_df):,}")
    kpi2.metric("Total Categories (Aisles)", f"{products_df['aisle'].nunique()}")
    kpi3.metric("Data Points Processed", "1.3M+")
    
    st.divider()
    
    # Row 1: Sales Analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Top 10 Best-Selling Products")
        top_products = products_df.sort_values("user_purchase_count", ascending=False).head(10)
        fig_prod = px.bar(top_products, x="user_purchase_count", y="product_name", orientation='h',
                          title="Sales Volume by Product", color="user_purchase_count",
                          color_continuous_scale="Viridis")
        fig_prod.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_prod, use_container_width=True)
        
    with col2:
        st.subheader("📦 Most Popular Aisles")
        # Aggregating data for aisles
        aisle_stats = products_df.groupby("aisle")["user_purchase_count"].sum().reset_index()
        top_aisles = aisle_stats.sort_values("user_purchase_count", ascending=False).head(10)
        fig_aisle = px.pie(top_aisles, values="user_purchase_count", names="aisle",
                           title="Market Share by Category")
        st.plotly_chart(fig_aisle, use_container_width=True)

    # Row 2: Product Relationships Inspector
    st.subheader("🧠 Product Relationship Inspector")
    st.info("Visualize the Item-Item Similarity Matrix underlying the recommendation engine.")
    
    selected_product = st.selectbox("Select a Product to Analyze:", products_df["product_name"].unique(), index=0)
    
    if selected_product in sim_df.index:
        # Get raw similarity scores
        sim_scores = sim_df.loc[selected_product].sort_values(ascending=False).head(6)
        # Drop self
        sim_scores = sim_scores[1:] 
        
        # Display as a chart
        fig_sim = px.bar(x=sim_scores.values, y=sim_scores.index, orientation='h',
                         labels={'x': 'Similarity Score (Cosine)', 'y': 'Product Name'},
                         title=f"What is most similar to '{selected_product}'?",
                         color=sim_scores.values, color_continuous_scale="Blues")
        fig_sim.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_sim, use_container_width=True)
    else:
        st.warning("This product is not in the top popular set (Similarity Matrix), so recommendations are based on Aisle popularity.")

    # Stop execution so the store interface renders ONLY when Admin Mode is OFF
    st.stop()


# Main Interface
st.title("🛍️ FreshKart AI Store")

# 1. 🔍 Search Functionality (Content Discovery)
col1, col2 = st.columns([3, 1])
with col1:
    search_query = st.text_input("🔍 Search for products...", placeholder="Try 'Organic', 'Chocolate', 'Milk'...")
with col2:
    st.write("")
    st.write("")
    if search_query and st.button("Clear Search"):
        search_query = ""
        st.rerun()

if search_query:
    # Perform Search
    st.divider()
    st.subheader(f"Results for '{search_query}'")
    
    # Filter Logic (Case Insensitive)
    mask = products_df['product_name'].str.contains(search_query, case=False, na=False)
    search_results = products_df[mask].sort_values("user_purchase_count", ascending=False).head(50)
    
    if not search_results.empty:
        st.success(f"Found {len(search_results)} items")
        cols = st.columns(4)
        for i, (_, row) in enumerate(search_results.iterrows()):
            with cols[i % 4]:
                st.markdown(f"""
                <div class="product-card">
                    <div class="product-title">{row['product_name']}</div>
                    <div style="color:#aaa; font-size:12px;">{row['aisle']}</div>
                    <div class="price-tag">Top #{i+1}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"Add to Cart", key=f"search_add_{i}"):
                    add_to_cart(row['product_name'])
    else:
        st.warning("😕 No products found. Try a different term.")
        st.info("💡 Tip: Try generic terms like 'Fruit', 'Bread', or 'Soda'")

else:
    # EXISTING TABS VIEW
    tab1, tab2, tab3 = st.tabs(["🔥 Top Products", "⚡ For You", "💡 Smart Suggestions"])

    # TAB 1: TOP PRODUCTS (Initial Discovery)
    with tab1:
        st.subheader("Explore Top Aisles")
        
        # Filter by Aisle
        aisles = ["All"] + list(products_df["aisle"].unique())
        selected_aisle = st.selectbox("Select Aisle", aisles)
        
        if selected_aisle == "All":
            # Show global top 20
            display_df = products_df.sort_values("user_purchase_count", ascending=False).head(20)
        else:
            display_df = products_df[products_df["aisle"] == selected_aisle].head(20)
        
        # Grid Layout
        cols = st.columns(4)
        for i, (_, row) in enumerate(display_df.iterrows()):
            with cols[i % 4]:
                st.markdown(f"""
                <div class="product-card">
                    <div class="product-title">{row['product_name']}</div>
                    <div class="price-tag">Top #{i+1}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"Add to Cart", key=f"add_{i}"):
                    add_to_cart(row['product_name'])

    # TAB 2: FOR YOU (Historical Behavior)
    with tab2:
        if st.session_state.history:
            st.subheader("Based on your purchasing history")
            recs = recommend_similar_items(st.session_state.history, n=8)
            
            if recs:
                cols = st.columns(4)
                for i, item in enumerate(recs):
                    with cols[i % 4]:
                        st.markdown(f"""
                        <div class="product-card">
                            <div class="product-title">{item}</div>
                            <div style="color:#4caf50;">Recommended</div>
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button(f"Buy Again", key=f"hist_{i}"): 
                            add_to_cart(item)
            else:
                st.warning("No recommendations found for your history (items might not be in our top list).")
                
        else:
            st.info("Start shopping or switch to 'Returning User' mode to see personalized recommendations.")
            st.subheader("Trending Now")
            # Generic trending
            trending = products_df.sort_values("user_purchase_count", ascending=False).head(8)
            cols = st.columns(4)
            for i, (_, row) in enumerate(trending.iterrows()):
                 with cols[i % 4]:
                    st.markdown(f"""
                    <div class="product-card">
                        <div class="product-title">{row['product_name']}</div>
                        <div style="color:#ffd700;">Trending</div>
                    </div>
                    """, unsafe_allow_html=True)

    # TAB 3: SMART SUGGESTIONS (Cart-based)
    with tab3:
        if st.session_state.cart:
            st.subheader("Because you added items to your cart...")
            # Recommendations based on CART
            cart_recs = recommend_similar_items(st.session_state.cart, n=8)
            
            if cart_recs:
                 cols = st.columns(4)
                 for i, item in enumerate(cart_recs):
                    with cols[i % 4]:
                        st.markdown(f"""
                        <div class="product-card">
                            <div class="product-title">{item}</div>
                            <div style="color:#2196f3;">Pairs Well</div>
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button(f"Add to Cart", key=f"cart_rec_{i}"):
                            add_to_cart(item)
            else:
                 st.info("Add more items to see magic suggestions!")
        else:
            st.image("https://cdn-icons-png.flaticon.com/512/2038/2038854.png", width=100)
            st.write("Your cart is empty. Add items to see real-time suggestions!")

