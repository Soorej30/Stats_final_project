def load_csv(file_path):
    import pandas as pd
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(file_path)

def save_csv(dataframe, file_path):
    """Save a DataFrame to a CSV file."""
    dataframe.to_csv(file_path, index=False)

def check_missing_values(dataframe):
    """Return a DataFrame showing the count of missing values for each column."""
    return dataframe.isnull().sum()

def format_column_names(dataframe):
    """Format column names to be lowercase and replace spaces with underscores."""
    dataframe.columns = dataframe.columns.str.lower().str.replace(' ', '_')
    return dataframe

def display_dataframe_info(dataframe):
    """Print the shape, data types, and summary statistics of a DataFrame."""
    print("Shape:", dataframe.shape)
    print("Data Types:\n", dataframe.dtypes)
    print("Summary Statistics:\n", dataframe.describe())