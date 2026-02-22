# src/data/clean_data.py
import pandas as pd
import numpy as np

def clean_diabetes_data(df):
    """
    清理糖尿病數據集

    步驟:
    1. 將不合理的 0 值替換為 NaN  
    2. 用中位數填補缺失值
    3. 驗證清理結果

    :param df: Description
    """ 
    # create a copy of the dataframe
    df_cleaned = df.copy()

    # define columns with invalid 0 values
    columns_to_clean = ['Glucose', 'BloodPressure', 'SkinThickness',
                        'Insulin', 'BMI']
    
    # replace 0 with NaN in these columns
    # fill missing values with median
    for col in columns_to_clean:
        df_cleaned[col] = df_cleaned[col].replace(0, np.nan)
        median_val = df_cleaned[col].median()
        df_cleaned[col] = df_cleaned[col].fillna(median_val)

    # verify cleaning (no 0s, no NaNs)
    null_counts = df_cleaned.isnull().sum()
    print('Missing values:', null_counts[null_counts > 0])

    return df_cleaned

# =============================================================================
# Testing - 添加這整個區塊到文件末尾
# =============================================================================

if __name__ == '__main__':
    """
    When you run this file directly, this code executes.
    When you import this file, this code is skipped.
    """
    
    print("=" * 60)
    print("Testing clean_data.py")
    print("=" * 60)
    
    # Step 1: Load data
    from load_data import load_diabetes_data
    
    print("\nStep 1: Loading data...")
    df = load_diabetes_data()
    print(f"✓ Loaded {len(df)} rows")
    
    # Step 2: Clean data 
    print("\nStep 2: Cleaning data...")
    df_cleaned = clean_diabetes_data(df)  
    
    # Step 3: Show results
    print("\nStep 3: Showing first 5 rows...")
    print(df_cleaned.head())
    
    # Step 4: Save
    print("\nStep 4: Saving cleaned data...")
    import os
    os.makedirs('data/processed', exist_ok=True)
    df_cleaned.to_csv('data/processed/diabetes_cleaned.csv', index=False)
    print("✓ Saved!")
    
    print("\n" + "=" * 60)
    print("✓ Done!")
    print("=" * 60)