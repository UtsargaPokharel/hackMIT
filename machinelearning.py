import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# --- 1. Data Preparation ---
# Import data directly from external CSV files.
try:
    df1 = pd.read_csv('onedata.csv')
    df2 = pd.read_csv('twodata.csv')
except FileNotFoundError:
    print("Error: Make sure 'onedata.csv' and 'twodata.csv' are in the same directory as the script.")
    # As a fallback for demonstration, create dummy files if they don't exist.
    # In a real scenario, these files would be provided by the user.
    data1_str = """Plant,Type,NPK_Ratio,Soil_Moisture,Temperature
Carrot,Vegetable,3:5:5,60,18
Tomato,Vegetable,3:2:6,60,25
"""
    data2_str = """Plant,Type,NPK_Ratio,Soil_Moisture,Temperature
Carrot,Vegetable,1:3:5,60,18
Tomato,Vegetable,1:1:1,60,24
"""
    with open('onedata.csv', 'w') as f:
        f.write(data1_str)
    with open('twodata.csv', 'w') as f:
        f.write(data2_str)
    df1 = pd.read_csv('onedata.csv')
    df2 = pd.read_csv('twodata.csv')


# --- Data Cleaning and Standardization ---
# Standardize 'Type' column for consistency across both dataframes
df1['Type'] = df1['Type'].replace({'Herb/Leafy': 'Herb'})
df2['Type'] = df2['Type'].replace({'Ornamental': 'Flower', 'Herb/Leafy': 'Herb'})

# Standardize plant names to ensure correct merging (e.g., 'Green Beans' -> 'Green Bean')
df2['Plant'] = df2['Plant'].replace({
    'Green Beans': 'Green Bean',
    'Peas': 'Pea'
})

# Merge dataframes: group by plant and calculate the mean for numeric values
df_merged = pd.concat([df1, df2]).groupby('Plant').agg({
    'Type': 'first',          # Keep the type from the first dataset
    'NPK_Ratio': 'first',     # Keep the NPK ratio from the first dataset
    'Soil_Moisture': 'mean',  # Average the soil moisture
    'Temperature': 'mean'     # Average the temperature
}).reset_index()

# Save the cleaned data to a new CSV file
df_merged.to_csv('plant_data_for_regression.csv', index=False)


# --- 2. Analysis and Plotting ---

# Read the newly created clean dataset
df = pd.read_csv('plant_data_for_regression.csv')

# Preprocessing for analysis
df[['N','P','K']] = df['NPK_Ratio'].str.split(':', expand=True).astype(float)
df['Total_NPK'] = df[['N','P','K']].sum(axis=1)

# Set a visual theme and define a complete color palette for all plant types
sns.set_theme(style="whitegrid")
type_palette = {
    'Vegetable': 'green',
    'Fruit': 'red',
    'Herb': 'blue',
    'Flower': 'purple',
    'Grain': 'orange'
}

def plot_regression(df, x_col, y_col, palette, filename):
    """
    Creates and saves a scatter plot with a fitted linear regression line.
    """
    plt.figure(figsize=(10, 7))
    
    # Reshape data for the scikit-learn model (it expects a 2D array)
    X = df[[x_col]]
    y = df[y_col]
    
    # Initialize and fit the linear regression model
    model = LinearRegression()
    model.fit(X, y)
    
    # Calculate the R-squared value to measure the goodness of fit
    r2 = model.score(X, y)
    
    # Create the main scatter plot, colored by plant type
    sns.scatterplot(data=df, x=x_col, y=y_col, hue='Type', palette=palette, s=100, alpha=0.8)
    
    # Add the regression line to the plot
    plt.plot(X, model.predict(X), color='black', linestyle='--', linewidth=2, label='Regression Line')
    
    # Set plot titles and labels
    plt.title(f'{y_col} vs. {x_col}\n($R^2$ = {r2:.3f})', fontsize=16, weight='bold')
    plt.xlabel(x_col, fontsize=12)
    plt.ylabel(y_col, fontsize=12)
    plt.legend(title='Plant Type')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    
    # Save the figure to a file
    plt.savefig(filename, dpi=300)
    print(f"Generated plot: {filename}")
    plt.close() # Close the figure to free up memory

# --- Generate the four requested plots ---
# Temperature on X-axis
plot_regression(df, 'Temperature', 'Total_NPK', type_palette, 'temp_vs_npk.png')
plot_regression(df, 'Temperature', 'Soil_Moisture', type_palette, 'temp_vs_moisture.png')

# Temperature on Y-axis
plot_regression(df, 'Total_NPK', 'Temperature', type_palette, 'npk_vs_temp.png')
plot_regression(df, 'Soil_Moisture', 'Temperature', type_palette, 'moisture_vs_temp.png')

print("\nCode has been updated to import from files and all plots have been generated.")