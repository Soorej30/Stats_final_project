import unittest
import pandas as pd
from src.data_processing import load_data, clean_data

class TestDataProcessing(unittest.TestCase):

    def setUp(self):
        # Load test data
        self.df = load_data('data/cleaned_data/combined_data_by_year.csv')

    def test_load_data(self):
        # Test if data is loaded correctly
        self.assertIsInstance(self.df, pd.DataFrame)
        self.assertFalse(self.df.empty)

    def test_clean_data(self):
        # Test cleaning function
        cleaned_df = clean_data(self.df)
        # Check for null values
        self.assertFalse(cleaned_df.isnull().values.any())
        # Check for expected data types
        self.assertEqual(cleaned_df.dtypes['year'], 'int64')
        self.assertEqual(cleaned_df.dtypes['some_feature'], 'float64')  # Replace 'some_feature' with an actual feature name

    def test_outlier_handling(self):
        # Test if outliers are handled correctly
        cleaned_df = clean_data(self.df)
        # Assuming 'value' is a feature that should not have outliers
        self.assertTrue((cleaned_df['value'] < 100).all())  # Replace 100 with the expected threshold

if __name__ == '__main__':
    unittest.main()