import nbformat as nbf
nb = nbf.read('/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb', as_version=4)

# Fix Q9: change step size to 0.1
for cell in nb.cells:
    if cell.cell_type == 'code' and '# Q9' in cell.source:
        cell.source = """# Q9
np.random.seed(42)
step = 0.1
weights = np.random.rand(3)
print(f"Step size: {step}")
print(f"Initial weights: {weights}")"""
        cell.outputs = []
        break

# Fix Q14: add StandardScaler for Part 3
for cell in nb.cells:
    if cell.cell_type == 'code' and '# Q14' in cell.source:
        cell.source = """# Q14
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings('ignore')

feature_cols = [c for c in boston_df.columns if c not in ['MEDV','B','highPriced']]
X_all = boston_df[feature_cols].values
y_all = boston_df['MEDV'].values

X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42)

# Scale features for better neural network performance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
print(f"Features ({len(feature_cols)}): {feature_cols}")
print("Note: Features are standardized using StandardScaler for better NN performance")"""
        cell.outputs = []
        break

# Clear all outputs for re-execution
for cell in nb.cells:
    if cell.cell_type == 'code':
        cell.outputs = []

nbf.write(nb, '/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb')
print("Fixed step size and added scaling")
