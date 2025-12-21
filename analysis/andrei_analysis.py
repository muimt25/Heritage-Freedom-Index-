import data_modelling as dm
import pandas as pd
import numpy as np

def add_region_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """Maps countries to macro-regions."""
    region_map = {
        # Europe
        'Albania': 'Europe', 'Armenia': 'Europe', 'Austria': 'Europe', 'Azerbaijan': 'Europe',
        'Belarus': 'Europe', 'Belgium': 'Europe', 'Bosnia and Herzegovina': 'Europe',
        'Bulgaria': 'Europe', 'Croatia': 'Europe', 'Cyprus': 'Europe', 'Czech Republic': 'Europe',
        'Denmark': 'Europe', 'Estonia': 'Europe', 'Finland': 'Europe', 'France': 'Europe',
        'Georgia': 'Europe', 'Germany': 'Europe', 'Greece': 'Europe', 'Hungary': 'Europe',
        'Iceland': 'Europe', 'Ireland': 'Europe', 'Italy': 'Europe', 'Latvia': 'Europe',
        'Lithuania': 'Europe', 'Luxembourg': 'Europe', 'Malta': 'Europe', 'Moldova': 'Europe',
        'North Macedonia': 'Europe', 'Netherlands': 'Europe', 'Norway': 'Europe', 'Poland': 'Europe', 'Portugal': 'Europe',
        'Romania': 'Europe', 'Russia': 'Europe', 'Slovakia': 'Europe', 'Slovenia': 'Europe',
        'Spain': 'Europe', 'Sweden': 'Europe', 'Switzerland': 'Europe', 'Türkiye': 'Europe',
        'United Kingdom': 'Europe',
        # Americas
        'Argentina': 'Americas', 'Barbados': 'Americas', 'Belize': 'Americas', 'Bolivia': 'Americas',
        'Brazil': 'Americas', 'Canada': 'Americas', 'Chile': 'Americas', 'Colombia': 'Americas',
        'Costa Rica': 'Americas', 'Dominican Republic': 'Americas', 'Ecuador': 'Americas',
        'El Salvador': 'Americas', 'Guatemala': 'Americas', 'Guyana': 'Americas', 'Haiti': 'Americas',
        'Honduras': 'Americas', 'Jamaica': 'Americas', 'Mexico': 'Americas', 'Nicaragua': 'Americas',
        'Panama': 'Americas', 'Paraguay': 'Americas', 'Peru': 'Americas', 'Suriname': 'Americas',
        'The Bahamas': 'Americas', 'Trinidad and Tobago': 'Americas', 'United States': 'Americas',
        'Uruguay': 'Americas',
        # Asia-Pacific
        'Australia': 'Asia-Pacific', 'Bangladesh': 'Asia-Pacific', 'Burma': 'Asia-Pacific',
        'Cambodia': 'Asia-Pacific', 'China': 'Asia-Pacific', 'Fiji': 'Asia-Pacific',
        'India': 'Asia-Pacific', 'Indonesia': 'Asia-Pacific', 'Japan': 'Asia-Pacific',
        'Kazakhstan': 'Asia-Pacific', 'Kyrgyz Republic': 'Asia-Pacific', 'Laos': 'Asia-Pacific',
        'Malaysia': 'Asia-Pacific', 'Mongolia': 'Asia-Pacific', 'Nepal': 'Asia-Pacific',
        'New Zealand': 'Asia-Pacific', 'Pakistan': 'Asia-Pacific', 'Singapore': 'Asia-Pacific',
        'South Korea': 'Asia-Pacific', 'Sri Lanka': 'Asia-Pacific', 'Taiwan': 'Asia-Pacific',
        'Tajikistan': 'Asia-Pacific', 'Thailand': 'Asia-Pacific', 'The Philippines': 'Asia-Pacific',
        'Vietnam': 'Asia-Pacific',
        # MENA
        'Algeria': 'MENA', 'Bahrain': 'MENA', 'Egypt': 'MENA', 'Israel': 'MENA',
        'Jordan': 'MENA', 'Kuwait': 'MENA', 'Lebanon': 'MENA', 'Morocco': 'MENA',
        'Oman': 'MENA', 'Qatar': 'MENA', 'Saudi Arabia': 'MENA', 'Tunisia': 'MENA',
        'United Arab Emirates': 'MENA',
        # Sub-Saharan Africa
        'Benin': 'Sub-Saharan Africa', 'Botswana': 'Sub-Saharan Africa', 'Burkina Faso': 'Sub-Saharan Africa',
        'Cabo Verde': 'Sub-Saharan Africa', 'Cameroon': 'Sub-Saharan Africa',
        'Central African Republic': 'Sub-Saharan Africa', 'Chad': 'Sub-Saharan Africa',
        "Côte d'Ivoire": 'Sub-Saharan Africa', 'Djibouti': 'Sub-Saharan Africa',
        'Equatorial Guinea': 'Sub-Saharan Africa', 'Eswatini': 'Sub-Saharan Africa',
        'Ethiopia': 'Sub-Saharan Africa', 'Gabon': 'Sub-Saharan Africa', 'Ghana': 'Sub-Saharan Africa',
        'Guinea': 'Sub-Saharan Africa', 'Guinea-Bissau': 'Sub-Saharan Africa', 'Kenya': 'Sub-Saharan Africa',
        'Madagascar': 'Sub-Saharan Africa', 'Malawi': 'Sub-Saharan Africa', 'Mali': 'Sub-Saharan Africa',
        'Mauritania': 'Sub-Saharan Africa', 'Mauritius': 'Sub-Saharan Africa',
        'Mozambique': 'Sub-Saharan Africa', 'Namibia': 'Sub-Saharan Africa', 'Niger': 'Sub-Saharan Africa',
        'Nigeria': 'Sub-Saharan Africa', 'Republic of Congo': 'Sub-Saharan Africa',
        'Rwanda': 'Sub-Saharan Africa', 'Senegal': 'Sub-Saharan Africa', 'Sierra Leone': 'Sub-Saharan Africa',
        'South Africa': 'Sub-Saharan Africa', 'Tanzania': 'Sub-Saharan Africa',
        'The Gambia': 'Sub-Saharan Africa', 'Togo': 'Sub-Saharan Africa', 'Uganda': 'Sub-Saharan Africa',
        'Zambia': 'Sub-Saharan Africa'
    }
    
    df = df.copy()
    df['region'] = df['country'].map(region_map)
    df = df.dropna(subset=['region'])
    return df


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
    fig, ax = plt.subplots(figsize=(14, 7))
    for region in trends['region'].unique():
        data = trends[trends['region'] == region]
        ax.plot(data['index_year'], data['overall_score'], 
                marker='o', linewidth=2.5, label=region, markersize=4)
    
    ax.set_xlabel('Year', fontsize=13)
    ax.set_ylabel('Average Overall Score', fontsize=13)
    ax.set_title(f'Evolution of Overall Economic Freedom by Region ({years[0]}–{years[1]})', 
                 fontsize=15, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Plot 2: Heatmap
    fig, ax = plt.subplots(figsize=(14, 8))
    component_cols = [c for c in changes.columns if c != 'overall_score']
    
    sns.heatmap(changes[component_cols], annot=True, fmt='.1f', 
                cmap='RdBu_r', center=0, linewidths=0.5,
                cbar_kws={'label': 'Change in Score Points'}, ax=ax)
    
    ax.set_title(f'Net Change in Economic Freedom Components ({years[0]}–{years[1]})', 
                 fontsize=15, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    
    print("\n✓ Analysis complete! Files saved:")
    print("  • overall_score_evolution.png")
    print("  • component_changes_heatmap.png")
    print("  • regional_trends_by_year.csv")
    print("  • net_component_changes.csv")
    print("\n" + "="*70)
    print("Net Changes by Region:")
    print("="*70)
    print(changes.round(2))

# Load and clean
df_raw = pd.read_csv('data\economic_freedom.csv')
df = dm.clean_heritage_dataset(df_raw, max_zero_count=5)
df = add_region_mapping(df)

print(f"Dataset: {len(df)} rows, {df['country'].nunique()} countries")
print(f"Period: {df['index_year'].min()}–{df['index_year'].max()}")
print(f"Regions: {sorted(df['region'].unique())}\n")

# Analyze and visualize
analyze_and_visualize(df)
