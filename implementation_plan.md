# Recommender System Implementation Plan

## Overview
The goal is to provide a robust pipeline for both Content-Based and Collaborative Filtering, along with a premium Streamlit GUI for visualization.

## 1. Data Pipeline
- **Source**: Instacart Market Basket Analysis dataset.
- **Preprocessing**: 
    - Merged `orders`, `order_products`, `products`, `aisles`, and `departments`.
    - Handled missing values (though minimal in this cleaned set).
    - Sampled data for the Collaborative Filtering user-item matrix to ensure low-latency interactions in the GUI.

## 2. Algorithms
### Content-Based Filtering
- **Features**: Combined `aisle` and `department` names.
- **Vectorization**: TF-IDF Vectorized product profiles.
- **Similarity**: Cosine Similarity measured between the target product and all other products.
- **Logic**: Recommends items from similar categories.

### Collaborative Filtering
- **Approach**: User-User Similarity.
- **Data Structure**: A pivot table of `user_id` vs `product_name`.
- **Similarity**: Cosine Similarity between user purchase vectors.
- **Logic**: Finds the top 10 most similar users and recommends items they bought that the target user hasn't tried yet.

## 3. GUI (Streamlit)
- **Aesthetics**: Dark mode with premium gradients and custom fonts.
- **Interactivity**:
    - **Dataset Exploration**: Dashboard showing top products and category distribution.
    - **Content Discovery**: Search similar products by name.
    - **Collaborative Discovery**: Enter User ID to get personalized recommendations.

## 4. Visualization
- **Charts**: Used Plotly for interactive bar and pie charts.
- **Explanation**: The GUI explicitly states why an item is recommended (category match vs. peer behavior).
