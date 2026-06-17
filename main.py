
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from src.pipeline  import run_pipeline
from src.src.visualize import (plot_eda, plot_elbow_silhouette,
                                plot_clusters_2d, plot_cluster_profiles,
                                plot_income_vs_score)
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def main():
    labels, X_scaled, X_pca, df_fe, feature_cols, k_stats, best_k, profile = run_pipeline()

    print("\n[+] Generating visualizations ...")
    df_raw = pd.read_csv(os.path.join(DATA_DIR, 'customers.csv'))

    plot_eda(df_raw)
    plot_elbow_silhouette(k_stats)
    plot_clusters_2d(X_pca, labels, best_k)
    plot_cluster_profiles(df_fe, labels, best_k)
    plot_income_vs_score(df_fe, labels, best_k)

    print("\n" + "=" * 65)
    print("  All done! Open the reports/ folder to see your charts.")
    print("  reports/eda.png")
    print("  reports/elbow_silhouette.png")
    print("  reports/clusters_2d.png")
    print("  reports/cluster_profiles.png")
    print("  reports/income_vs_score.png")
    print("=" * 65)


if __name__ == '__main__':
    main()