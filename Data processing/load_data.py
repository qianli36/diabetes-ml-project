"""
src/data/load_data.py
"""

import pandas as pd
import numpy as np
import os 

def load_diabetes_data(filepath='data/raw/diabetes.csv'):
    """
    Docstring for load_diabetes_data
    
    :param filepath: Description
    """

    # Check if file exists 
    if os.path.exists(filepath):
        print(f'Loading data from {filepath}')
        df = pd.read_csv(filepath)
        print(f'Loaded {df.shape[0]} rows x {df.shape[1]} columns')
    else:
        print(f'File not found: {filepath}')
        print('Creating sample data...')
        df = create_sample_data(save_path=filepath)

    validate_data(df)
    return df

def create_sample_data(n_samples=768, save_path='data/raw/diabetes.csv'):
    """
    Create sample diabetes dataset with realistic values.

    Docstring for create_sample_data
    
    :param n_samples: int, 768
    :param save_path: str

    Returns
    -------
    pandas.DataFrame
        Generated diabetes dataset
    """

    # set seed for reproductibility
    np.random.seed(42)

    # create data dictionary
    data = {
        'Pregnancies': np.random.randint(0, 18, n_samples),
        'Glucose': np.random.randint(0, 200, n_samples),
        'BloodPressure': np.random.randint(0, 125, n_samples),
        'SkinThickness': np.random.randint(0, 100, n_samples),
        'Insulin': np.random.randint(0, 850, n_samples),
        'BMI': np.round(np.random.uniform(0, 68, n_samples), 1),
        'DiabetesPedigreeFunction': np.round(np.random.uniform(0.078, 2.42, n_samples), 3),
        'Age': np.random.randint(21, 82, n_samples),
        'Outcome': np.random.choice([0, 1], n_samples, p=[0.651, 0.349])
    }

    # create dataframe
    df = pd.DataFrame(data)

    # add data quality issues(0 values)
    # about 5% of Glucose should be 0
    n_glucose_zero = int(n_samples * 0.05)
    glucose_zero_indices = np.random.choice(n_samples, n_glucose_zero, replace=False)
    df.loc[glucose_zero_indices, 'Glucose'] = 0

    # about 4% of BloodPressure should be 0
    n_bp_zero = int(n_samples * 0.04)
    bp_zero_indices = np.random.choice(n_samples, n_bp_zero, replace=False)
    df.loc[bp_zero_indices, 'BloodPressure'] = 0

    # about 20% of Insulin should be 0
    n_insulin_zero = int(n_samples * 0.20)
    insulin_zero_indices = np.random.choice(n_samples, n_insulin_zero, replace=False)
    df.loc[insulin_zero_indices, 'Insulin'] = 0

    # about 1% of BMI should be 0
    n_bmi_zero = int(n_samples * 0.01)
    bmi_zero_indices = np.random.choice(n_samples, n_bmi_zero, replace=False)
    df.loc[bmi_zero_indices, 'BMI'] = 0

    # create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # save to csv
    df.to_csv(save_path, index=False)
    print(f'Created and saved data to {save_path}')

    return df

def validate_data(df):
    """
    Docstring for validate_data
    
    :param df: pandas.DataFrame
            Diabetes dataset to validate 
    Returns
    -------
    bool
        True if valid
    Raises
    -------
    ValueError
        If dataframe doesn't have correct shape or columns
    """
    # explected columns
    expected_columns = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
    ]

    # check number of columns
    if df.shape[1] != 9:
        raise ValueError(f'Expected 9 columns, got {df.shape[1]}')
    
    # check column names
    missing_columns = set(expected_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f'Missing columns: {missing_columns}')
    
    # check Outcome values
    if not df['Outcome'].isin([0, 1]).all():
        raise ValueError('Outcome column must only contain 0 or 1')
    
    # check for negative values in specific columns
    non_negative_columns = ['Age', 'Pregnancies']
    for col in non_negative_columns:
        if (df[col] < 0).any():
            raise ValueError(f'{col} cannot have negative values')
        
    print('Data validation passed')
    return True

def get_data_summary(df):
    """
    Print a summary of the dataset.

    Docstring for get_data_summary
    
    :param df: pandas.DataFrame
            Diabetes dataset 
    """
    print('\n' + '=' * 60)
    print('DATA SUMMARY')
    print('\n' * 60 )
    
    # Basic info
    print(f'\nDataset shape: {df.shape[0]} rows x {df.shape[1]} columns')

    # Outcome distribution
    outcome_counts = df['Outcome'].value_counts()
    diabetes_rate = (df['Outcome'] == 1).mean() * 100
    print(f'\nTarget varibale (Outcome):')
    print(f'    None-diabetic(0): {outcome_counts[0]} ({100-diabetes_rate:.1f}%)')
    print(f'    Diabetic(1):      {outcome_counts[1]} ({diabetes_rate:.1f}%)')

    # Feature ranges
    print(f'\nFeature range:')
    for col in df.columns:
        if col != 'Outcome':
            print(f'    {col:<25} [{df[col].min():.1f} - {df[col].max():.1f}]')
    
    # Check for zeros (data quality issues)
    print(f'\nData quality issues (0 values):')
    zero_counts = (df == 0).sum()
    for col, count in zero_counts.items():
        if count > 0 and col != 'Outcome':
            print(f'    {col:<25} {count} zeros ({count/len(df)*100:.1f}%)')
    print('=' * 60)

# ============================================================
# TESTING
# ============================================================

if __name__ == '__main__':
    """
    Test the module when run directly.
    """
    print("=" * 60)
    print("Testing load_data.py")
    print("=" * 60)
    
    # Test 1: Load data
    print("\nTest 1: Loading data...")
    df = load_diabetes_data()
    print(f"✓ Loaded data with shape {df.shape}")
    
    # Test 2: Validate data
    print("\nTest 2: Validating data...")
    validate_data(df)
    
    # Test 3: Show summary
    print("\nTest 3: Data summary...")
    get_data_summary(df)
    
    # Test 4: Display sample
    print("\nTest 4: First 5 rows:")
    print(df.head())
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)