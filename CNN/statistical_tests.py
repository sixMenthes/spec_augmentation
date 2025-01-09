import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

def analyze_experimental_results(file_paths, condition_names):
    """
    Analyzes results from different experimental conditions using t-tests.
    
    Parameters:
    -----------
    file_paths : dict
        Dictionary mapping condition names to their results CSV files
        e.g., {'baseline': 'baseline_results.csv', 'condition1': 'condition1_results.csv'}
    condition_names : list
        List of condition names in the order you want them compared
        
    Returns:
    --------
    dict
        Dictionary containing t-test results and summary statistics
    """
    # Load all results
    results = {}
    for condition, file_path in file_paths.items():
        results[condition] = pd.read_csv(file_path)
    
    # Calculate accuracy for each condition
    accuracies = {
        condition: df['Correct_Prediction'].mean() 
        for condition, df in results.items()
    }
    
    # Perform pairwise t-tests
    t_test_results = {}
    for cond1, cond2 in combinations(condition_names, 2):
        # Get correct/incorrect predictions for both conditions
        data1 = results[cond1]['Correct_Prediction']
        data2 = results[cond2]['Correct_Prediction']
        
        # Perform t-test
        t_stat, p_val = stats.ttest_ind(data1, data2)
        
        # Store results
        t_test_results[f'{cond1} vs {cond2}'] = {
            't_statistic': t_stat,
            'p_value': p_val,
            'significant': p_val < 0.05,
            'mean_diff': data1.mean() - data2.mean()
        }
    
    # Create visualization
    plt.figure(figsize=(10, 6))
    accuracies_list = [accuracies[condition] for condition in condition_names]
    
    # Bar plot
    plt.bar(condition_names, accuracies_list)
    plt.ylabel('Accuracy')
    plt.title('Model Performance Across Conditions')
    
    # Add significance annotations
    max_height = max(accuracies_list)
    y_offset = max_height * 0.05
    
    for i, (test_name, result) in enumerate(t_test_results.items()):
        cond1, cond2 = test_name.split(' vs ')
        x1 = condition_names.index(cond1)
        x2 = condition_names.index(cond2)
        y = max_height + y_offset * (i + 1)
        
        plt.plot([x1, x2], [y, y], 'k-')
        sig_symbol = '***' if result['p_value'] < 0.001 else '**' if result['p_value'] < 0.01 else '*' if result['p_value'] < 0.05 else 'ns'
        plt.text((x1 + x2) / 2, y, sig_symbol, ha='center', va='bottom')
    
    plt.tight_layout()
    
    return {
        'accuracies': accuracies,
        't_tests': t_test_results,
        'summary': pd.DataFrame({
            'Accuracy': accuracies,
            'Sample_Size': {condition: len(df) for condition, df in results.items()}
        })
    }

# Example usage:
"""
file_paths = {
    'baseline': 'results/baseline_predictions.csv',
    'condition1': 'results/condition1_predictions.csv',
    'condition2': 'results/condition2_predictions.csv'
}

condition_names = ['baseline', 'condition1', 'condition2']

results = analyze_experimental_results(file_paths, condition_names)

# Print results
print("\nAccuracies:")
print(results['summary'])

print("\nStatistical Tests:")
for test_name, test_results in results['t_tests'].items():
    print(f"\n{test_name}:")
    print(f"t-statistic: {test_results['t_statistic']:.4f}")
    print(f"p-value: {test_results['p_value']:.4f}")
    print(f"Significant: {test_results['significant']}")
    print(f"Mean difference: {test_results['mean_diff']:.4f}")
"""