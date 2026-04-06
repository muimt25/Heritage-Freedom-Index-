import unittest

import pandas as pd

import analysis.analysis_rq2 as rq2
import analysis.analysis_rq4 as rq4
import analysis.data_modelling as dm


DATA_PATH = "data/economic_freedom.csv"


class ProjectPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw_df = pd.read_csv(DATA_PATH)
        cls.clean_df = dm.clean_heritage_dataset(raw_df)
        cls.region_df = dm.add_region_column(cls.clean_df)

    def test_prepare_integrity_rule_of_law_df_includes_region(self):
        rq3_df = dm.prepare_integrity_rule_of_law_df(self.clean_df)
        self.assertIn("region", rq3_df.columns)
        self.assertTrue((rq3_df["region"].notna()).all())

    def test_region_mapping_has_expected_regions(self):
        expected_regions = {
            "Americas",
            "Asia-Pacific",
            "Europe",
            "Middle East/North Africa",
            "Sub-Saharan Africa",
        }
        self.assertEqual(set(self.region_df["region"].unique()), expected_regions)

    def test_cluster_names_are_assigned(self):
        clustered = rq2.run_kmeans_government_size(self.clean_df, k=3)
        named = rq2.name_clusters(clustered)
        self.assertFalse(named["cluster_name"].isna().any())

    def test_rq4_returns_expected_regions(self):
        ax = rq4.plot_regional_patterns(self.clean_df)
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        self.assertIn("Middle East/North Africa", labels)


if __name__ == "__main__":
    unittest.main()
