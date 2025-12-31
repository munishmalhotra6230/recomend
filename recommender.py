import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle
import os

class RecommenderSystem:
    def __init__(self, data_path='data_user/'):
        self.data_path = data_path
        self.products = None
        self.orders = None
        self.order_products = None
        self.aisles = None
        self.departments = None
        self.final_df = None
        self.product_profiles = None
        self.tfidf_matrix = None
        self.user_item_matrix = None
        self.user_similarity_df = None
        self.item_item_matrix = None
        self.item_similarity_df = None
        self.product_user_counts = None

    def load_data(self):
        print("Loading data...")
        self.aisles = pd.read_csv(os.path.join(self.data_path, 'aisles.csv'))
        self.departments = pd.read_csv(os.path.join(self.data_path, 'departments.csv'))
        self.products = pd.read_csv(os.path.join(self.data_path, 'products.csv'))
        self.order_products = pd.read_csv(os.path.join(self.data_path, 'order_products__train.csv'))
        self.orders = pd.read_csv(os.path.join(self.data_path, 'orders.csv'))
        
        # Merge data for current interactions (train set)
        self.final_df = self.order_products.merge(self.orders, on='order_id') \
                                            .merge(self.products, on='product_id') \
                                            .merge(self.aisles, on='aisle_id') \
                                            .merge(self.departments, on='department_id')
        
        # Calculate GLOBAL popularity from prior orders (Total unique user purchases)
        print("Analyzing prior transactions for global popularity (3.2M rows)...")
        try:
            # Chunking to save memory on large files
            chunk_size = 1000000
            popularity_agg = pd.Series(dtype='float64') # Start as float for additions
            
            # Read in chunks for memory safety
            for chunk in pd.read_csv(os.path.join(self.data_path, 'order_products__prior.csv'), 
                                     usecols=['product_id'], chunksize=chunk_size):
                counts = chunk['product_id'].value_counts()
                popularity_agg = popularity_agg.add(counts, fill_value=0)
            
            # Convert to DataFrame for merging
            pop_df = popularity_agg.reset_index()
            pop_df.columns = ['product_id', 'purchase_count']
            
            # Merge counts into products table
            self.products = self.products.merge(pop_df, on='product_id', how='left')
            self.products['user_purchase_per_item'] = self.products['purchase_count'].fillna(0).astype('int64')
            self.products.drop(columns=['purchase_count'], inplace=True)
            
            print(f"Successfully mapped popularity for {len(self.products)} products.")
            # Verification Log
            top_5 = self.products.sort_values('user_purchase_per_item', ascending=False).head(3)
            print("Sample Purchase Counts:\n", top_5[['product_name', 'user_purchase_per_item']])
            
        except Exception as e:
            print(f"Prior data load failed: {e}. Falling back to train set stats.")
            train_counts = self.order_products['product_id'].value_counts().reset_index()
            train_counts.columns = ['product_id', 'user_purchase_per_item']
            self.products = self.products.merge(train_counts, on='product_id', how='left')
            self.products['user_purchase_per_item'] = self.products['user_purchase_per_item'].fillna(0).astype('int64')
        
        print("Data Loading Core Complete.")

    def prepare_content_based(self):
        print("Preparing content-based filtering...")
        # Create a product profile based on aisle and department names
        # We include our calculated 'user_purchase_per_item' here
        product_profiles = self.products.merge(self.aisles, on='aisle_id').merge(self.departments, on='department_id')
        product_profiles['features'] = product_profiles['aisle'] + " " + product_profiles['department']
        
        # Use TF-IDF on features to get a similarity matrix
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(product_profiles['features'])
        
        # Reset index to ensure alignment with TF-IDF matrix rows
        self.product_profiles = product_profiles.reset_index(drop=True)
        self.tfidf_matrix = tfidf_matrix
        print(f"Content-based profiles created with {self.product_profiles.shape[0]} products.")

    def get_content_recommendations(self, product_name, top_n=10):
        if product_name not in self.product_profiles['product_name'].values:
            return None
        
        idx = self.product_profiles[self.product_profiles['product_name'] == product_name].index[0]
        
        # Compute cosine similarity for this product against all others
        cosine_sim = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        
        # Get indices of top similar products
        sim_scores = list(enumerate(cosine_sim))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        
        product_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]
        
        # Pull relevant recommendations including the user_purchase_per_item column
        recommendations = self.product_profiles.iloc[product_indices].copy()
        recommendations['similarity_score'] = scores
        
        return recommendations[['product_name', 'aisle', 'department', 'similarity_score', 'user_purchase_per_item']]

    def prepare_collaborative_filtering(self, sample_size=30000, n_components=50):
        print(f"Preparing Matrix Factorization (SVD) with sample size {sample_size}...")
        # Step 1: Prepare Matrix
        subset = self.final_df[['user_id', 'product_name', 'reordered']].head(sample_size)
        
        # User-Item Matrix (Purchase Frequency)
        print("Creating User-Item Pivot...")
        self.user_item_matrix = subset.pivot_table(index='user_id', columns='product_name', values='reordered', aggfunc='sum').fillna(0)
        
        # Step 2: Matrix Factorization (SVD)
        # This is the "True" Collaborative Filtering approach
        print(f"Running TruncatedSVD (n_components={n_components})...")
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        # We factorize the Items (Transpose of the matrix)
        latent_matrix = svd.fit_transform(self.user_item_matrix.T)
        
        # Step 3: Create Item-Item Latent Similarity Matrix
        print("Calculating Latent Similarity...")
        self.item_similarity_df = pd.DataFrame(
            cosine_similarity(latent_matrix),
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )
        
        # User Similarity for User-User CF (Standard)
        self.user_similarity_df = pd.DataFrame(
            cosine_similarity(self.user_item_matrix),
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        
        print("SVD Matrix Factorization complete.")

    def get_item_item_recommendations(self, product_name, top_n=10):
        if self.item_similarity_df is None or product_name not in self.item_similarity_df.index:
            return None
        
        # Get scores and sort
        scores = self.item_similarity_df[product_name].sort_values(ascending=False)
        
        # Drop the self product
        scores = scores.drop(labels=[product_name], errors='ignore')
        
        # Create a clean DataFrame
        recommendations = scores.head(top_n).reset_index()
        recommendations.columns = ['product_name', 'similarity_score']
        return recommendations

    def get_collaborative_recommendations(self, user_id, top_n=10):
        if user_id not in self.user_item_matrix.index:
            return None
        
        # Find similar users
        similar_users = self.user_similarity_df[user_id].sort_values(ascending=False).index[1:top_n+1]
        
        # Get products bought by similar users but not by this user
        user_products = self.user_item_matrix.loc[user_id]
        user_products = user_products[user_products > 0].index.tolist()
        
        similar_users_products = self.user_item_matrix.loc[similar_users].sum().sort_values(ascending=False)
        recommendations = similar_users_products[~similar_users_products.index.isin(user_products)]
        
        # Create a clean DataFrame
        result = recommendations.head(top_n).reset_index()
        result.columns = ['product_name', 'reco_score']
        return result

    def search_by_query(self, query, top_n=20):
        """
        Uses TF-IDF to find products that best match a free-text search query.
        """
        # We need a TF-IDF vectorizer for product names to do "Search Recommendation"
        # Let's use the existing features but also include the name for search
        if not hasattr(self, 'search_tfidf'):
            print("Initializing Search Recommender index...")
            self.search_tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
            # Combine name, aisle, and department for a rich search index
            search_corpus = self.product_profiles['product_name'] + " " + \
                            self.product_profiles['aisle'] + " " + \
                            self.product_profiles['department']
            self.search_matrix = self.search_tfidf.fit_transform(search_corpus)
        
        # Vectorize the query
        query_vec = self.search_tfidf.transform([query])
        
        # Calculate similarity
        sim_scores = cosine_similarity(query_vec, self.search_matrix).flatten()
        
        # Get top matches
        top_indices = sim_scores.argsort()[-top_n:][::-1]
        results = self.product_profiles.iloc[top_indices].copy()
        results['search_score'] = sim_scores[top_indices]
        
        # Sort by popularity (votes) among the top semantic matches
        return results.sort_values(by=['search_score', 'user_purchase_per_item'], ascending=False)

    def get_typeahead_suggestions(self, query, top_n=10):
        """
        Fast prefix and fuzzy matching for autocomplete behavior.
        """
        if not query or len(query) < 1:
            return pd.DataFrame()
            
        # 1. Try Prefix match (Fastest and most logical for typeahead)
        starts_with = self.product_profiles[self.product_profiles['product_name'].str.startswith(query.title(), na=False)]
        
        # 2. Try Contains match
        contains = self.product_profiles[self.product_profiles['product_name'].str.contains(query, case=False, na=False)]
        
        # Combine and prioritize prefix, then sort by popularity
        combined = pd.concat([starts_with, contains]).drop_duplicates(subset='product_name')
        
        # Sort: Prefix matches first, then by user purchase volume
        combined['is_prefix'] = combined['product_name'].str.startswith(query.title(), na=False)
        return combined.sort_values(by=['is_prefix', 'user_purchase_per_item'], ascending=False).head(top_n)

if __name__ == "__main__":
    recommender = RecommenderSystem()
    recommender.load_data()
    recommender.prepare_content_based()
    recommender.prepare_collaborative_filtering()
    
    # Test
    print("\nContent Recommendations for 'Banana':")
    print(recommender.get_content_recommendations('Banana'))
    
    print("\nCollaborative Recommendations for User 1:")
    print(recommender.get_collaborative_recommendations(1))
