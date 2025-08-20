import pandas as pd

class RecommendationEngine:
    """
    A simple engine to load and query a disease recommendation dataset from a CSV file.
    """
    def __init__(self, csv_filepath):
        try:
            self.df = pd.read_csv(csv_filepath)
            self.df.set_index('disease_key', inplace=True)
        except FileNotFoundError:
            raise FileNotFoundError(f"Error: The file '{csv_filepath}' was not found.")
        except Exception as e:
            raise Exception(f"An error occurred while loading the CSV: {e}")

    def get_recommendation(self, disease_key):
        """
        Fetches the full recommendation details for a given disease key.
        """
        try:
            recommendation_series = self.df.loc[disease_key]
            return recommendation_series.to_dict()
        except KeyError:
            print(f"Warning: Disease key '{disease_key}' not found in the dataset.")
            return {}