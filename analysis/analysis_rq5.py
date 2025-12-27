import pandas as pd
import numpy as np


def analyze_and_visualize(df: pd.DataFrame):
    """Performs regional analysis and creates visualizations."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Get numeric columns
    components = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'index_year']
    
    # Aggregate by region and year
    trends = df.groupby(['region', 'index_year'])[components].mean().reset_index()
    
    # Calculate changes
    years = (df['index_year'].min(), df['index_year'].max())
    start = trends[trends['index_year'] == years[0]].set_index('region')[components]
    end = trends[trends['index_year'] == years[1]].set_index('region')[components]
    changes = end - start
    
    # Setup style
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Line chart
    fig1, ax1 = plt.subplots(figsize=(14, 7))
    for region in trends['region'].unique():
        data = trends[trends['region'] == region]
        ax1.plot(data['index_year'], data['overall_score'],
                marker='o', linewidth=2.5, label=region, markersize=4)
    
    ax1.set_xlabel('Year', fontsize=13)
    ax1.set_ylabel('Average Overall Score', fontsize=13)
    ax1.set_title(f'Evolution of Overall Economic Freedom by Region ({years[0]}–{years[1]})',
                 fontsize=15, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax1.grid(alpha=0.3)
    fig1.tight_layout()

    # Plot 2: Heatmap
    fig2, ax2 = plt.subplots(figsize=(14, 8))
    component_cols = [c for c in changes.columns if c != 'overall_score']
    
    sns.heatmap(changes[component_cols], annot=True, fmt='.1f', 
                cmap='RdBu_r', center=0, linewidths=0.5,
                cbar_kws={'label': 'Change in Score Points'}, ax=ax2)
    
    ax2.set_title(f'Net Change in Economic Freedom Components ({years[0]}–{years[1]})',
                 fontsize=15, fontweight='bold')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    fig2.tight_layout()

    return ax1, ax2
