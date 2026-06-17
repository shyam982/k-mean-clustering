"""
Visualization module — Customer Segmentation Charts
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

REPORT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'reports'))

PALETTE = ['#6C63FF','#FF6B6B','#4ECDC4','#FFEAA7','#96CEB4','#FF9FF3','#54A0FF']

plt.rcParams.update({
    'figure.facecolor' : '#0F0F1A',
    'axes.facecolor'   : '#1A1A2E',
    'axes.edgecolor'   : '#2D2D4E',
    'text.color'       : '#E0E0F0',
    'axes.labelcolor'  : '#E0E0F0',
    'xtick.color'      : '#A0A0C0',
    'ytick.color'      : '#A0A0C0',
    'grid.color'       : '#2D2D4E',
    'grid.linestyle'   : '--',
    'grid.alpha'       : 0.5,
})


def plot_eda(df):
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle('Customer Segmentation — Exploratory Data Analysis',
                 fontsize=22, fontweight='bold', color='#E0E0F0', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # 1. Age distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df['Age'], bins=30, color=PALETTE[0], alpha=0.85, edgecolor='none')
    ax1.axvline(df['Age'].mean(), color=PALETTE[1], lw=2, ls='--',
                label=f"Mean={df['Age'].mean():.0f}")
    ax1.set_title('Age Distribution', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Count')
    ax1.legend(framealpha=0.3)

    # 2. Income vs Spending Score
    ax2 = fig.add_subplot(gs[0, 1])
    sc = ax2.scatter(df['Annual_Income_k'], df['Spending_Score'],
                     c=df['Age'], cmap='plasma', alpha=0.6, s=20)
    plt.colorbar(sc, ax=ax2).set_label('Age', color='#A0A0C0')
    ax2.set_title('Income vs Spending Score\n(colour = Age)',
                  fontsize=13, fontweight='bold')
    ax2.set_xlabel('Annual Income ($k)')
    ax2.set_ylabel('Spending Score (1-100)')

    # 3. Gender split pie
    ax3 = fig.add_subplot(gs[0, 2])
    gcount = df['Gender'].value_counts()
    wedges, texts, autotexts = ax3.pie(
        gcount.values, labels=gcount.index,
        colors=[PALETTE[0], PALETTE[1]],
        autopct='%1.1f%%', startangle=90,
        textprops={'color': '#E0E0F0'})
    for at in autotexts:
        at.set_fontsize(11)
    ax3.set_title('Gender Distribution', fontsize=13, fontweight='bold')

    # 4. Annual Spend
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(df['Annual_Spend'].dropna(), bins=30,
             color=PALETTE[2], alpha=0.85, edgecolor='none')
    ax4.set_title('Annual Spend Distribution', fontsize=13, fontweight='bold')
    ax4.set_xlabel('Annual Spend ($)')
    ax4.set_ylabel('Count')

    # 5. Preferred Category
    ax5 = fig.add_subplot(gs[1, 1])
    cat  = df['Preferred_Category'].value_counts()
    bars = ax5.barh(cat.index, cat.values,
                    color=[PALETTE[i % len(PALETTE)] for i in range(len(cat))],
                    alpha=0.85)
    ax5.set_title('Preferred Shopping Category', fontsize=13, fontweight='bold')
    ax5.set_xlabel('Count')
    ax5.spines[:].set_visible(False)
    for bar, v in zip(bars, cat.values):
        ax5.text(bar.get_width()+3, bar.get_y()+bar.get_height()/2,
                 str(v), va='center', fontsize=9, color='#E0E0F0')

    # 6. Correlation heatmap
    ax6 = fig.add_subplot(gs[1, 2])
    num_df = df[['Age','Annual_Income_k','Spending_Score',
                 'Annual_Spend','Visit_Frequency','Return_Rate']]
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask,
                cmap=sns.diverging_palette(240, 10, as_cmap=True),
                center=0, ax=ax6, annot=True, fmt='.2f',
                annot_kws={'size': 8}, linewidths=0.5,
                linecolor='#2D2D4E', cbar_kws={'shrink': 0.7})
    ax6.set_title('Feature Correlation', fontsize=13, fontweight='bold')
    ax6.tick_params(labelsize=7)

    path = os.path.join(REPORT_DIR, 'eda.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_elbow_silhouette(k_stats):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Finding Optimal Number of Clusters (K)',
                 fontsize=18, fontweight='bold', color='#E0E0F0')
    fig.patch.set_facecolor('#0F0F1A')

    ks     = k_stats['k_range']
    best_k = ks[np.argmax(k_stats['silhouettes'])]

    # Elbow curve
    ax1 = axes[0]
    ax1.plot(ks, k_stats['inertias'], 'o-', color=PALETTE[0], lw=2.5, ms=8)
    ax1.axvline(best_k, color=PALETTE[1], lw=2, ls='--', label=f'Optimal K={best_k}')
    ax1.set_title('Elbow Curve — Inertia', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Number of Clusters (K)')
    ax1.set_ylabel('Inertia (Within-cluster SSE)')
    ax1.set_xticks(ks)
    ax1.set_facecolor('#1A1A2E')
    ax1.spines[:].set_color('#2D2D4E')
    ax1.legend(framealpha=0.3)

    # Silhouette bars
    ax2 = axes[1]
    colors_sil = [PALETTE[1] if k == best_k else PALETTE[2] for k in ks]
    bars = ax2.bar(ks, k_stats['silhouettes'], color=colors_sil, alpha=0.85)
    ax2.set_title('Silhouette Score per K', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Number of Clusters (K)')
    ax2.set_ylabel('Silhouette Score (higher = better)')
    ax2.set_xticks(ks)
    ax2.set_facecolor('#1A1A2E')
    ax2.spines[:].set_visible(False)
    for bar, v in zip(bars, k_stats['silhouettes']):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                 f'{v:.3f}', ha='center', fontsize=8, color='#E0E0F0')

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, 'elbow_silhouette.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_clusters_2d(X_pca, labels, best_k):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Customer Segments — PCA 2D Projection',
                 fontsize=18, fontweight='bold', color='#E0E0F0')
    fig.patch.set_facecolor('#0F0F1A')

    segment_names = {
        0: 'Budget Shoppers',      1: 'Standard Customers',
        2: 'Premium Loyalists',    3: 'Young High-Spenders',
        4: 'Wealthy Low-Spenders',
    }

    for ax, (title, alpha) in zip(axes, [
        ('Cluster Assignments', 0.7),
        ('Cluster Density',     0.3),
    ]):
        for k in range(best_k):
            mask  = labels == k
            color = PALETTE[k % len(PALETTE)]
            name  = segment_names.get(k, f'Cluster {k}')
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=color, alpha=alpha,
                       s=30 if alpha > 0.5 else 60,
                       label=name, edgecolors='none')

            cx = X_pca[mask, 0].mean()
            cy = X_pca[mask, 1].mean()
            ax.scatter(cx, cy, c=color, s=250, marker='*',
                       edgecolors='white', linewidths=1.5, zorder=5)
            ax.annotate(f'C{k}', (cx, cy), fontsize=9, fontweight='bold',
                        color='white', ha='center', va='bottom',
                        xytext=(0, 10), textcoords='offset points')

        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('PCA Component 1')
        ax.set_ylabel('PCA Component 2')
        ax.set_facecolor('#1A1A2E')
        ax.spines[:].set_color('#2D2D4E')
        ax.legend(fontsize=8, framealpha=0.3, loc='upper right')

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, 'clusters_2d.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_cluster_profiles(df_fe, labels, best_k):
    df_fe = df_fe.copy()
    df_fe['Cluster'] = labels

    features    = ['Age','Annual_Income_k','Spending_Score','Annual_Spend','Visit_Frequency']
    labels_feat = ['Age','Income\n($k)','Spend\nScore','Annual\nSpend','Visits']

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Cluster Profiles — Key Feature Averages',
                 fontsize=18, fontweight='bold', color='#E0E0F0')
    fig.patch.set_facecolor('#0F0F1A')
    axes = axes.flatten()

    segment_names = {
        0: 'Budget Shoppers',      1: 'Standard Customers',
        2: 'Premium Loyalists',    3: 'Young High-Spenders',
        4: 'Wealthy Low-Spenders',
    }

    for k in range(min(best_k, 5)):
        ax    = axes[k]
        mask  = df_fe['Cluster'] == k
        vals  = [df_fe.loc[mask, f].mean() for f in features]
        color = PALETTE[k % len(PALETTE)]
        name  = segment_names.get(k, f'Cluster {k}')
        count = mask.sum()

        bars = ax.bar(labels_feat, vals, color=color, alpha=0.85)
        ax.set_title(f'Cluster {k}: {name}\n({count} customers)',
                     fontsize=11, fontweight='bold', color=color)
        ax.set_facecolor('#1A1A2E')
        ax.spines[:].set_visible(False)
        ax.tick_params(colors='#A0A0C0', labelsize=8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                    f'{v:.0f}', ha='center', fontsize=8, color='#E0E0F0')

    # Cluster sizes
    ax_last      = axes[5]
    cluster_sizes = [int((df_fe['Cluster']==k).sum()) for k in range(best_k)]
    seg_labels    = [f"C{k}" for k in range(best_k)]
    ax_last.bar(seg_labels, cluster_sizes,
                color=[PALETTE[k % len(PALETTE)] for k in range(best_k)],
                alpha=0.85)
    ax_last.set_title('Cluster Size Distribution', fontsize=11, fontweight='bold')
    ax_last.set_facecolor('#1A1A2E')
    ax_last.spines[:].set_visible(False)
    for i, v in enumerate(cluster_sizes):
        ax_last.text(i, v+3, str(v), ha='center', fontsize=9, color='#E0E0F0')

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, 'cluster_profiles.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_income_vs_score(df_fe, labels, best_k):
    df_fe = df_fe.copy()
    df_fe['Cluster'] = labels

    segment_names = {
        0: 'Budget Shoppers',      1: 'Standard Customers',
        2: 'Premium Loyalists',    3: 'Young High-Spenders',
        4: 'Wealthy Low-Spenders',
    }

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Income vs Spending Score — Cluster View',
                 fontsize=18, fontweight='bold', color='#E0E0F0')
    fig.patch.set_facecolor('#0F0F1A')

    for ax, (x_col, x_label) in zip(axes, [
        ('Annual_Income_k', 'Annual Income ($k)'),
        ('Age',             'Age'),
    ]):
        for k in range(best_k):
            mask  = df_fe['Cluster'] == k
            color = PALETTE[k % len(PALETTE)]
            name  = segment_names.get(k, f'Cluster {k}')
            ax.scatter(df_fe.loc[mask, x_col],
                       df_fe.loc[mask, 'Spending_Score'],
                       c=color, alpha=0.65, s=40, label=name)

        ax.set_title(f'{x_label} vs Spending Score', fontsize=13, fontweight='bold')
        ax.set_xlabel(x_label)
        ax.set_ylabel('Spending Score (1-100)')
        ax.set_facecolor('#1A1A2E')
        ax.spines[:].set_color('#2D2D4E')
        ax.legend(fontsize=8, framealpha=0.3)

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, 'income_vs_score.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
    plt.close(fig)
    print(f"  Saved -> {path}")