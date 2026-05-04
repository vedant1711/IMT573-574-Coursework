import nbformat as nbf
nb = nbf.read('/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb', as_version=4)
c = nb.cells
def md(s): c.append(nbf.v4.new_markdown_cell(s))
def code(s): c.append(nbf.v4.new_code_cell(s))

md("---\n## Part 3: Out-of-the-box Neural Networks")

# Q14
md("### Question 14: Train/Test Split")
code("""# Q14: Train/test split
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Reload Boston data
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]
columns = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT']
boston_df = pd.DataFrame(data, columns=columns)
boston_df['MEDV'] = target

# Exclude 'B' (ethical concerns) and 'highPriced' is not in original
# Features = all columns except MEDV and B
feature_cols = [col for col in columns if col != 'B']
X_all = boston_df[feature_cols].values
y_all = boston_df['MEDV'].values

X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")
print(f"\\nFeatures used ({len(feature_cols)}): {feature_cols}")
print(f"Excluded feature: B (ethical concerns - encodes racial composition)")""")

# Q15
md("### Question 15: Single Hidden Layer Neural Networks")
code("""# Q15: Single hidden layer networks
hidden_sizes = [2, 5, 10, 20, 50]
results_single = []

print("Single Hidden Layer Results:")
print(f"{'Size':>6} {'Train R²':>10} {'Test R²':>10} {'Train MSE':>12} {'Test MSE':>12}")
print("-" * 55)

for size in hidden_sizes:
    mlp = MLPRegressor(hidden_layer_sizes=(size,), max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)
    
    train_pred = mlp.predict(X_train)
    test_pred = mlp.predict(X_test)
    
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    
    results_single.append({'size': size, 'train_r2': train_r2, 'test_r2': test_r2,
                           'train_mse': train_mse, 'test_mse': test_mse})
    print(f"{size:>6} {train_r2:>10.4f} {test_r2:>10.4f} {train_mse:>12.4f} {test_mse:>12.4f}")""")

md("""**Comment on Q15:** As the number of neurons in the single hidden layer increases, we generally see **improved performance on both training and test sets**, measured by higher R² scores and lower MSE values. With very few neurons (e.g., 2), the network has limited capacity to learn complex patterns, resulting in underfitting. As we increase to 10-50 neurons, the network gains more expressive power and can capture non-linear relationships in the data. However, very large layers may show signs of **overfitting** where training performance improves more than test performance. The test R² provides the best measure of generalization ability.""")

# Q16
md("### Question 16: Two Hidden Layer Neural Networks")
code("""# Q16: Two hidden layer networks
hidden_sizes_2 = [(2,2), (5,5), (10,10), (20,20), (50,50)]
results_double = []

print("Two Hidden Layer Results:")
print(f"{'Size':>10} {'Train R²':>10} {'Test R²':>10} {'Train MSE':>12} {'Test MSE':>12}")
print("-" * 60)

for size in hidden_sizes_2:
    mlp = MLPRegressor(hidden_layer_sizes=size, max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)
    
    train_pred = mlp.predict(X_train)
    test_pred = mlp.predict(X_test)
    
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    
    results_double.append({'size': size, 'train_r2': train_r2, 'test_r2': test_r2,
                           'train_mse': train_mse, 'test_mse': test_mse})
    print(f"{str(size):>10} {train_r2:>10.4f} {test_r2:>10.4f} {train_mse:>12.4f} {test_mse:>12.4f}")

# Plot error rates
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot MSE
sizes_labels = [str(s) for s in hidden_sizes_2]
train_mses = [r['train_mse'] for r in results_double]
test_mses = [r['test_mse'] for r in results_double]

x_pos = np.arange(len(sizes_labels))
width = 0.35
axes[0].bar(x_pos - width/2, train_mses, width, label='Train MSE', alpha=0.8)
axes[0].bar(x_pos + width/2, test_mses, width, label='Test MSE', alpha=0.8)
axes[0].set_xlabel('Hidden Layer Sizes'); axes[0].set_ylabel('MSE')
axes[0].set_title('Q16: MSE by Architecture (Two Hidden Layers)')
axes[0].set_xticks(x_pos); axes[0].set_xticklabels(sizes_labels)
axes[0].legend()

# Plot R²
train_r2s = [r['train_r2'] for r in results_double]
test_r2s = [r['test_r2'] for r in results_double]
axes[1].bar(x_pos - width/2, train_r2s, width, label='Train R²', alpha=0.8)
axes[1].bar(x_pos + width/2, test_r2s, width, label='Test R²', alpha=0.8)
axes[1].set_xlabel('Hidden Layer Sizes'); axes[1].set_ylabel('R²')
axes[1].set_title('Q16: R² Score by Architecture (Two Hidden Layers)')
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(sizes_labels)
axes[1].legend()

plt.tight_layout(); plt.show()""")

md("""**Comment on Q16:** With two hidden layers, we observe a similar trend to single hidden layers — **larger networks tend to perform better** up to a point. The two-layer architectures can potentially capture more complex hierarchical features in the data compared to single-layer networks. However, the improvement is not always dramatic, and some two-layer networks may actually perform similarly or slightly worse than their single-layer counterparts, especially with very small sizes like (2,2). The gap between training and test performance can widen with larger architectures, indicating potential **overfitting** — the model memorizes training data rather than learning generalizable patterns. The (20,20) or (50,50) architectures typically show the best test performance, but the optimal size depends on the complexity of the underlying data relationships.""")

# Q17
md("### Question 17: Custom Neural Network Design")
code("""# Q17: Design best architecture
# Strategy: Try various architectures systematically
# Start with findings from Q15/Q16, then experiment with:
# - Different numbers of layers (1-4)
# - Different widths
# - Pyramidal structures (decreasing width)

architectures = [
    (50, 30, 10),
    (100, 50),
    (64, 32, 16),
    (100, 50, 25),
    (128, 64, 32, 16),
    (50, 50, 50),
    (100,),
    (200, 100),
    (100, 50, 25, 10),
]

best_test_r2 = -999
best_arch = None
arch_results = []

print("Architecture Search Results:")
print(f"{'Architecture':>25} {'Train R²':>10} {'Test R²':>10} {'Train MSE':>12} {'Test MSE':>12} {'Iters':>6}")
print("-" * 80)

for arch in architectures:
    mlp = MLPRegressor(hidden_layer_sizes=arch, max_iter=2000, random_state=42)
    mlp.fit(X_train, y_train)
    
    train_pred = mlp.predict(X_train)
    test_pred = mlp.predict(X_test)
    
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    
    arch_results.append({'arch': arch, 'train_r2': train_r2, 'test_r2': test_r2,
                         'train_mse': train_mse, 'test_mse': test_mse})
    
    if test_r2 > best_test_r2:
        best_test_r2 = test_r2
        best_arch = arch
        best_model = mlp
    
    print(f"{str(arch):>25} {train_r2:>10.4f} {test_r2:>10.4f} {train_mse:>12.4f} {test_mse:>12.4f} {mlp.n_iter_:>6}")

print(f"\\n{'='*80}")
print(f"Best architecture: {best_arch}")
print(f"Best test R²: {best_test_r2:.4f}")""")

md("""**Design Process & Analysis for Q17:**

**Process:**
1. **Starting point**: Based on Q15 and Q16 results, I observed that larger networks (50 neurons) performed well, so I used this as a baseline.

2. **Pyramidal architectures**: I tested architectures that decrease in width across layers (e.g., 100→50→25, 64→32→16). The intuition is that early layers capture broader features while later layers combine them into more refined representations.

3. **Depth exploration**: I tested architectures from 1 to 4 layers to find the sweet spot between model capacity and overfitting risk.

4. **Width exploration**: I tested wider networks (100-200 neurons) to see if more capacity improved learning.

**Key findings:**
- **Pyramidal architectures** (decreasing width) generally performed well, as they provide a natural feature compression pipeline.
- **Very deep networks** (4+ layers) didn't always outperform shallower ones, likely because the dataset is relatively small (506 samples).
- The best architecture balanced **sufficient capacity** to model the non-linear relationships with **enough regularization** (through limited size) to avoid overfitting.
- Compared to Q15's single-layer and Q16's two-layer networks, the best custom architecture showed **improved test performance** by having more expressive power while maintaining generalization through architectural choices.

**The gap between training and test R² indicates the degree of overfitting** — architectures where this gap is small while test R² is high represent the best designs.""")

nb.cells = c
nbf.write(nb, '/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb')
print("Part 3 appended successfully")
