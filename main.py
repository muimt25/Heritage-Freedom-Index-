import pandas as pd
import analysis.data_modelling as dm
import analysis.analysis_rq2 as rq2

# Load and clean dataset
dataset = pd.read_csv("data/economic_freedom.csv")
dataset = dm.clean_heritage_dataset(dataset)

# Run RQ2 analysis
clustered = rq2.run_kmeans_government_size(dataset, k=3)
clustered_named = rq2.name_clusters(clustered)

# Print title + explanation text (metadata)
print(rq2.title_rq2)
print(rq2.text_rq2)

# Print cluster summary
print(rq2.summarize_clusters(clustered_named))

# Create and show plot
fig_rq2 = rq2.plot_kmeans_clusters(clustered_named)
fig_rq2.show()

