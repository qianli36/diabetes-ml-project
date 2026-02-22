import pandas as pd

# ============================================================
# compare_groups
# ============================================================

def compare_groups(df):
    """
    Compare diabetes vs non-diabetic patinents
    
    :param df: Description
    """

    # create two groups
    diabetic = df[df['Outcome'] == 1]
    non_diabetic = df[df['Outcome'] == 0]

    # select and compare features
    features = ['Glucose', 'BMI', 'Age', 'BloodPressure']

    # calculate means
    diabetic_mean = diabetic[features].mean()
    non_diabetic_mean = non_diabetic[features].mean()

    # calculate diff
    differences = diabetic_mean - non_diabetic_mean

    # create result dataframe
    comparison_df = pd.DataFrame({
        'Feature' : features,
        'Diabetic' : diabetic_mean,
        'Non-Diabetic' : non_diabetic_mean,
        'Difference' : differences
    })

    return comparison_df


# ===================================================
# identify_high_risk_patients
# ===================================================

def identify_high_risk_patients(df):
    """
    Docstring for identify_high_risk_patients
    
    :param df: Description
    df: pandas.DataFrame
        Cleaned diabetes data
    returns
    -------
    dict
        Dictionary with risk analysis results
    """
    results = {}

    ## High glucose patients (glucose > 140)
    # filter
    high_glucose = df[df['Glucose'] > 140]

    # calculate population
    count = len(high_glucose)

    # diabetes rate
    diabetes_rate = high_glucose['Outcome'].mean() * 100

    # save in dictionary
    results['high_glucose'] = {
        'count' : count,
        'diabetes_rate' : diabetes_rate
    }

    ## High BMI patients (BMI > 30)
    high_bmi = df[df['BMI'] > 30]
    count = len(high_bmi)
    diabetes_rate = high_bmi['Outcome'].mean() * 100
    results['high_bmi'] = {
        'count' : count,
        'diabetes_rate' : diabetes_rate
    }

    ## Combined high risk (Glucose > 140 AND BMI > 30)
    high_risk = df[(df['Glucose'] > 140) & (df['BMI'] > 30)]
    count = len(high_risk)
    diabetes_rate = high_risk['Outcome'].mean() * 100
    results['high_risk'] = {
        'count' : count,
        'diabetes_rate' : diabetes_rate
    }

    ## Return results
    return results


# ===================================================
# calculate_correlations
# ===================================================

def calculate_correclations(df):
    """
    Calculate correlation between features and outcome
    
    Parameters:
    ------------
    df : pandas.DataFrame
        Cleaned diabetes data]

    Returns
    -------
    Pandas.Series
        Correlations sorted by absolute value (DESC)
    """

    # calculate the correlation matrix
    corr_matrix = df.corr()

    # get outcome's correlation
    correlations = corr_matrix['Outcome']

    # remove Outcome
    correlations = correlations.drop('Outcome')

    # order
    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    # return 
    return correlations


# ===================================================
# analyze_by_age_group
# ===================================================

def analyze_by_age_groups(df):
    """
    Analyze diabetes rate by age groups

    Parameters 
    ----------
    df : pandas.DataFrame
        Cleaned diabetes data

    Returns
    -------
    pandas.DataFrame
        Age group analysis
    """

    # create age group
    df['AgeGroup'] = pd.cut(df['Age'],
                            bins=[0, 30, 45, 60, 100],
                            labels=['Young(<30)', 'Adult(30-45)',
                                    'Middle(45-60)', 'Senior(>60)'])
    
    # order by age group
    age_stats = df.groupby('AgeGroup')['Outcome'].agg(['mean', 'count'])

    # mean -> percentage
    age_stats['mean'] = age_stats['mean'] * 100

    # rename columns
    age_stats.columns = ['Diabetes Rate (%)', 'Count']

    # return 
    return age_stats


# ===================================================
# generate_eda_report
# ===================================================

def generate_eda_report(df):
    """
    Generate complete EDA report

    Parameters
    ----------
    df: pandas.DataFrame
        Cleaned diabetes data
    """

    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS REPORT")
    print("=" * 70)

    # ============================================
    # Dataset Overview
    # ============================================
    print("\n1. DATASET OVERVIEW")
    print("-" * 70)

    # print basic info
    total_patient = len(df)
    diabetes_patient = (df['Outcome'] == 1).sum()
    diabetes_rate = (df['Outcome'] == 1).mean() * 100

    # ============================================
    # Group Comparison
    # ============================================
    print('\nDIABETIC VS NON-DIABETIC COMPARISON')
    print('-' * 70)

    # call func compare_groups
    comparison = compare_groups(df)
    print(comparison)

    # ============================================
    # Feature Correlations
    # ============================================
    print('\nFEATURE CORRELATIONS')
    print('-' * 70)

    # call func calculate_correlations()
    correlations = calculate_correclations(df)
    print(correlations)

    # ============================================
    # High-Risk Analysis
    # ============================================
    print('\nFEATURE CORRELATIONS')
    print('-' * 70)

    # call func identify_high_risk_patients()
    identify_high_risk_patients = identify_high_risk_patients
    print(identify_high_risk_patients)

    # ============================================
    # Age Group Analysis
    # ============================================
    print("\n5. AGE GROUP ANALYSIS")
    print("-" * 70)    

    # call func
    analyze_by_age_groups = analyze_by_age_groups
    print(analyze_by_age_groups)


    # ============================================
    # Key Findings Summary
    # ============================================
    print("\n6. KEY FINDINGS SUMMARY")
    print("-" * 70)
    print("""
    ✓ Glucose is the strongest predictor (correlation: 0.493)
    ✓ High glucose patients have 68.8% diabetes rate
    ✓ Combined high risk (Glucose>140 & BMI>30) have 75.7% diabetes rate
    ✓ Middle age group (45-60) has highest risk
    ✓ Data quality: 652 invalid 0 values were cleaned
    """)    
    print("=" * 70)

#  ========= TESTING ========
if __name__ == '__main__':
    """Test the function."""
     # ========= TESTING COMPARE_GROUPS =========
    print("=" * 60)
    print("Testing compare_groups()")
    print("=" * 60)
    
    # Load cleaned data
    df = pd.read_csv('data/processed/diabetes_cleaned.csv')
    print(f"\nLoaded {len(df)} rows")
    
    # Compare groups
    print("\nComparing diabetic vs non-diabetic patients...\n")
    comparison = compare_groups(df)
    
    # Display results
    print(comparison)
    
    # Highlight key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS:")
    print("=" * 60)
    
    for _, row in comparison.iterrows():
        feature = row['Feature']
        diff = row['Difference']
        sign = "higher" if diff > 0 else "lower"
        print(f"{feature:15} is {abs(diff):6.1f} {sign} in diabetic patients")
    
    print("=" * 60)

    # ========= TESTING IDENTIFY_HIGH_RISK_PATIENTS =========
    # Test identify_high_risk_patients
    print("\n" + "=" * 60)
    print("Testing identify_high_risk_patients()")
    print("=" * 60)
    
    risk_analysis = identify_high_risk_patients(df)
    
    # Display results
    print("\nHIGH-RISK PATIENT ANALYSIS:")
    print("-" * 60)
    
    for risk_type, stats in risk_analysis.items():
        print(f"\n{risk_type.replace('_', ' ').title()}:")
        print(f"  Count: {stats['count']}")
        print(f"  Diabetes Rate: {stats['diabetes_rate']:.1f}%")
    
    print("=" * 60)

     # ========= TESTING CALCULATE_CORRELATIONS =========
     # Test calculate_correlations
    print("\n" + "=" * 60)
    print("Testing calculate_correlations()")
    print("=" * 60)

    correlations = calculate_correclations(df)

    print("\nFeature Correlations with Diabetes:")
    print("-" * 60)
    for feature, corr in correlations.items():
        print(f"{feature:25} {corr:+.3f}")

    print("\nTop 3 most correlated features:")
    for i, (feature, corr) in enumerate(correlations.head(3).items(), 1):
        print(f"  {i}. {feature}: {corr:.3f}")

    print("=" * 60)

    # ========= TESTING ANALYZE BY AGE GROUP =========
    # Test analyze_by_age_groups
    print("\n" + "=" * 60)
    print("Testing analyze_by_age_groups()")
    print("=" * 60)

    age_analysis = analyze_by_age_groups(df)

    print("\nDiabetes Rate by Age Group:")
    print("-" * 60)
    print(age_analysis)

    print("\nKey Insight:")
    highest_rate_group = age_analysis['Diabetes Rate (%)'].idxmax()
    highest_rate = age_analysis['Diabetes Rate (%)'].max()
    print(f"  Highest risk group: {highest_rate_group} ({highest_rate:.1f}%)")

    print("=" * 60)