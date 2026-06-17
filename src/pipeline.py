
import numpy as np
import pandas as pd
import warnings
import os
import json
import joblib
from datetime import datetime
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.impute import SimpleImputer

np.random.seed(42)

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_DIR  = os.path.join(os.path.dirname(__file__), '..', 'models')
REPORT_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports')
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def generate_dataset(n=1000):
    rng = np.random.default_rng(42)

    segments = {
        'Budget Shoppers'      : dict(n=200, age=(45,60), income=(15,35),  score=(10,35),  spend=(50,200)),
        'Standard Customers'   : dict(n=250, age=(25,55), income=(40,65),  score=(40,65),  spend=(200,600)),
        'Premium Loyalists'    : dict(n=150, age=(30,50), income=(70,100), score=(70,95),  spend=(600,1500)),
        'Young Spenders'       : dict(n=200, age=(18,28), income=(15,40),  score=(70,99),  spend=(300,900)),
        'High Income Low Spend': dict(n=200, age=(35,65), income=(80,137), score=(10,40),  spend=(100,400)),
    }

    rows = []
    for seg_name, p in segments.items():
        sn      = p['n']
        ages    = rng.uniform(p['age'][0],    p['age'][1],    sn)
        incomes = rng.uniform(p['income'][0], p['income'][1], sn)
        scores  = rng.uniform(p['score'][0],  p['score'][1],  sn)
        spends  = rng.uniform(p['spend'][0],  p['spend'][1],  sn)
        genders = rng.choice(['Male','Female'], sn)
        visits  = rng.integers(1, 20, sn)
        returns = rng.integers(0, 5,  sn)
        cats    = rng.choice(['Electronics','Clothing','Grocery','Sports','Beauty'], sn)
        for i in range(sn):
            rows.append({
                'CustomerID'        : len(rows)+1,
                'Gender'            : genders[i],
                'Age'               : ages[i],
                'Annual_Income_k'   : incomes[i],
                'Spending_Score'    : scores[i],
                'Annual_Spend'      : spends[i],
                'Visit_Frequency'   : visits[i],
                'Return_Rate'       : returns[i],
                'Preferred_Category': cats[i],
                'TrueSegment'       : seg_name,
            })

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df['CustomerID'] = range(1, len(df)+1)

    for col in ['Annual_Income_k','Spending_Score','Annual_Spend']:
        mask = rng.random(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    return df


def engineer_features(df):
    df = df.copy()

    df['Income_Score_Ratio'] = df['Annual_Income_k'] / (df['Spending_Score'] + 1)
    df['Spend_Per_Visit']    = df['Annual_Spend'] / (df['Visit_Frequency'] + 1)
    df['Age_Group']          = pd.cut(df['Age'],
                                      bins=[0,25,35,50,65,100],
                                      labels=[1,2,3,4,5]).astype(float)
    df['Is_High_Income']     = (df['Annual_Income_k'] > 70).astype(int)
    df['Is_High_Spender']    = (df['Spending_Score']  > 65).astype(int)
    df['Value_Segment']      = (df['Annual_Income_k'] * df['Spending_Score'] / 100).round(1)

    le = LabelEncoder()
    df['Gender_enc']   = le.fit_transform(df['Gender'].astype(str))
    df['Category_enc'] = le.fit_transform(df['Preferred_Category'].astype(str))

    return df


def find_optimal_k(X_scaled, k_range=range(2, 11)):
    inertias    = []
    silhouettes = []
    db_scores   = []
    ch_scores   = []

    for k in k_range:
        km     = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
        db_scores.append(davies_bouldin_score(X_scaled, labels))
        ch_scores.append(calinski_harabasz_score(X_scaled, labels))

    return {
        'k_range'    : list(k_range),
        'inertias'   : inertias,
        'silhouettes': silhouettes,
        'db_scores'  : db_scores,
        'ch_scores'  : ch_scores,
    }


SEGMENT_NAMES = {
    0: 'Budget Shoppers',
    1: 'Standard Customers',
    2: 'Premium Loyalists',
    3: 'Young High-Spenders',
    4: 'Wealthy Low-Spenders',
}


def profile_clusters(df, labels):
    df = df.copy()
    df['Cluster'] = labels
    df['Segment'] = df['Cluster'].map(SEGMENT_NAMES)

    profile = df.groupby('Cluster').agg(
        Count            =('Cluster','count'),
        Avg_Age          =('Age','mean'),
        Avg_Income       =('Annual_Income_k','mean'),
        Avg_Score        =('Spending_Score','mean'),
        Avg_Annual_Spend =('Annual_Spend','mean'),
        Avg_Visits       =('Visit_Frequency','mean'),
    ).round(1)
    return profile


def run_pipeline():
    print("=" * 65)
    print("  CUSTOMER SEGMENTATION — Task-02 | Prodigy Infotech")
    print("=" * 65)

    print("\n[1/6] Generating dataset ...")
    df = generate_dataset(1000)
    df.to_csv(os.path.join(DATA_DIR, 'customers.csv'), index=False)
    print(f"      Shape   : {df.shape}")
    print(f"      Missing : {df.isnull().sum().sum()} cells")

    print("\n[2/6] Engineering features ...")
    df_fe = engineer_features(df)
    feature_cols = [
        'Age','Annual_Income_k','Spending_Score',
        'Annual_Spend','Visit_Frequency','Return_Rate',
        'Income_Score_Ratio','Spend_Per_Visit','Age_Group',
        'Is_High_Income','Is_High_Spender','Value_Segment',
        'Gender_enc','Category_enc',
    ]
    print(f"      Features: {len(feature_cols)}")

    print("\n[3/6] Preprocessing ...")
    imputer  = SimpleImputer(strategy='median')
    X        = imputer.fit_transform(df_fe[feature_cols])
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(imputer, os.path.join(MODEL_DIR, 'imputer.pkl'))
    joblib.dump(scaler,  os.path.join(MODEL_DIR, 'scaler.pkl'))

    print("\n[4/6] Finding optimal K (Elbow + Silhouette) ...")
    k_stats = find_optimal_k(X_scaled)
    best_k  = k_stats['k_range'][np.argmax(k_stats['silhouettes'])]
    print(f"      Best K  : {best_k}  (Silhouette = {max(k_stats['silhouettes']):.4f})")

    print(f"\n[5/6] Training K-Means with K={best_k} ...")
    kmeans = KMeans(n_clusters=best_k, init='k-means++',
                    n_init=20, max_iter=500, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    joblib.dump(kmeans, os.path.join(MODEL_DIR, 'kmeans.pkl'))

    sil = silhouette_score(X_scaled, labels)
    db  = davies_bouldin_score(X_scaled, labels)
    ch  = calinski_harabasz_score(X_scaled, labels)
    print(f"      Silhouette Score      : {sil:.4f}")
    print(f"      Davies-Bouldin Score  : {db:.4f}")
    print(f"      Calinski-Harabasz     : {ch:.1f}")

    pca    = PCA(n_components=2, random_state=42)
    X_pca  = pca.fit_transform(X_scaled)
    joblib.dump(pca, os.path.join(MODEL_DIR, 'pca.pkl'))

    print("\n[6/6] Profiling clusters & saving report ...")
    profile = profile_clusters(df_fe, labels)
    print("\n" + profile.to_string())

    df_fe['Cluster'] = labels
    df_fe['Segment'] = df_fe['Cluster'].map(SEGMENT_NAMES)
    df_fe.to_csv(os.path.join(DATA_DIR, 'customers_clustered.csv'), index=False)

    report = {
        'generated_at'     : datetime.now().isoformat(),
        'n_customers'      : int(len(df)),
        'n_features'       : int(len(feature_cols)),
        'optimal_k'        : int(best_k),
        'silhouette_score' : round(float(sil), 4),
        'davies_bouldin'   : round(float(db), 4),
        'calinski_harabasz': round(float(ch), 1),
        'feature_names'    : feature_cols,
        'k_search'         : k_stats,
        'cluster_profile'  : profile.to_dict(),
    }
    with open(os.path.join(REPORT_DIR, 'results.json'), 'w') as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 65)
    print("  Pipeline complete!")
    print("=" * 65)
    return labels, X_scaled, X_pca, df_fe, feature_cols, k_stats, best_k, profile


if __name__ == '__main__':
    run_pipeline()