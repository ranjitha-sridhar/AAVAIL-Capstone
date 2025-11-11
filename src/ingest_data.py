import pandas as pd

def load_data(path='data/sales_data.csv'):
    """
    Load sales data from CSV.
    """
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    """
    Preprocess data to create features for the model.
    """
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Create basic features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    
    # Aggregate by country and date
    df_agg = df.groupby(['date', 'country']).agg({
        'revenue':'sum',
        'purchases':'sum',
        'total_views':'sum',
        'day_of_week':'first',
        'month':'first'
    }).reset_index()
    
    return df_agg

if __name__ == "__main__":
    df = load_data()
    df_processed = preprocess_data(df)
    print(df_processed.head())
