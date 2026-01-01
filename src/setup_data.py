import pandas as pd
import numpy as np
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

def create_data():
    print("Loading data...")
    # Assumes running from 'src' or root. Adjusting for 'src' execution context but using absolute or robust relative paths is safer.
    # If running from root: data_user is in root.
    # If running from src: data_user is in ../data_user
    
    # Let's use absolute path relative to this script location for robustness
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    data_path = os.path.join(project_root, "data_user")
    artifacts_path = os.path.join(project_root, "artifacts")
    
    if not os.path.exists(data_path):
        # Fallback if running from root
        data_path = os.path.join(current_dir, "data_user")
        if not os.path.exists(data_path):
             data_path = r"c:\Users\Laptop Zone PTK\Desktop\recomend\data_user"

    aisles = pd.read_csv(os.path.join(data_path, "aisles.csv"))
    departments = pd.read_csv(os.path.join(data_path, "departments.csv"))
    order_products = pd.read_csv(os.path.join(data_path, "order_products__train.csv"))
    orders = pd.read_csv(os.path.join(data_path, "orders.csv"))
    products = pd.read_csv(os.path.join(data_path, "products.csv"))
    
    print("Merging dataframes...")
    op_orders = orders.merge(order_products, on="order_id")
    op_orders_prod = op_orders.merge(products, on="product_id")
    op_orders_prod_dept = op_orders_prod.merge(departments, on="department_id")
    Final_df = op_orders_prod_dept.merge(aisles, on="aisle_id")
    
    print("Creating recommendation tables...")
    recommend_on_aisle = Final_df.groupby(["aisle", "product_name"])["user_id"].nunique().sort_values(ascending=False).reset_index()
    recommend_on_aisle.rename(columns={"user_id": "user_purchase_count"}, inplace=True)
    popular_items = recommend_on_aisle[recommend_on_aisle["user_purchase_count"] > 100].copy()
    
    print(f"Top products table shape: {recommend_on_aisle.shape}")
    print(f"Popular products table shape (for sim matrix): {popular_items.shape}")
    
    top_500_products = popular_items.head(500)["product_name"].tolist()
    
    print("Building co-occurrence matrix for top 500 items...")
    df_filtered = Final_df[Final_df["product_name"].isin(top_500_products)]
    basket = pd.crosstab(df_filtered['order_id'], df_filtered['product_name'])
    item_user_matrix = basket.T
    sim_matrix = cosine_similarity(item_user_matrix)
    sim_df = pd.DataFrame(sim_matrix, index=item_user_matrix.index, columns=item_user_matrix.index)
    
    print("Saving artifacts...")
    with open(os.path.join(artifacts_path, "recommend_on_aisle.pkl"), "wb") as f:
        pickle.dump(recommend_on_aisle, f)
        
    with open(os.path.join(artifacts_path, "simi.pkl"), "wb") as f:
        pickle.dump(sim_df, f)

        
    print("Setup complete.")

if __name__ == "__main__":
    create_data()
