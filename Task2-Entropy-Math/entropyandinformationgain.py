import numpy as np

def entropy(target_col):
    elements, counts = np.unique(target_col, return_counts=True)
    entropy_val = np.sum([(-counts[i]/np.sum(counts)) * np.log2(counts[i]/np.sum(counts)) 
                          for i in range(len(elements))])
    return entropy_val

def info_gain(data, split_attribute_name, target_name):
    # Calculate total entropy
    total_entropy = entropy(data[target_name])
    
    # Calculate weighted entropy for the feature
    vals, counts = np.unique(data[split_attribute_name], return_counts=True)
    weighted_entropy = np.sum([(counts[i]/np.sum(counts)) * 
                                entropy(data.where(data[split_attribute_name]==vals[i]).dropna()[target_name]) 
                                for i in range(len(vals))])
    
    return total_entropy - weighted_entropy

# Example usage with the provided dataset logic
import pandas as pd

data_dict = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Play Tennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
df = pd.DataFrame(data_dict)

ig_outlook = info_gain(df, 'Outlook', 'Play Tennis')
print(f"Information Gain for Outlook: {ig_outlook:.4f}")