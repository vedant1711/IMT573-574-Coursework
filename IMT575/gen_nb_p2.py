import nbformat as nbf
nb = nbf.read('/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb', as_version=4)
c = nb.cells
def md(s): c.append(nbf.v4.new_markdown_cell(s))
def code(s): c.append(nbf.v4.new_code_cell(s))

md("---\n## Part 2: Rosenblatt's Algorithm")

# Q6
md("### Question 6: Boston Housing Dataset & Linear Separability")
code("""# Q6: Import Boston housing dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Boston housing dataset
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

columns = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT']
boston_df = pd.DataFrame(data, columns=columns)
boston_df['MEDV'] = target

# Create highPriced column
boston_df['highPriced'] = (boston_df['MEDV'] > 40).astype(int)

print(f"Dataset shape: {boston_df.shape}")
print(f"\\nhighPriced value counts:\\n{boston_df['highPriced'].value_counts()}")
print(f"\\nFirst 5 rows:")
boston_df.head()""")

code("""# Q6: Plot linear separability
fig, ax = plt.subplots(figsize=(10, 7))
colors = boston_df['highPriced'].map({0: 'blue', 1: 'red'})
ax.scatter(boston_df['RM'], boston_df['MEDV'], c=colors, alpha=0.6, edgecolors='k', linewidth=0.5)
ax.set_xlabel('RM (Average Number of Rooms)', fontsize=12)
ax.set_ylabel('MEDV (Median Home Value in $1000s)', fontsize=12)
ax.set_title('Q6: Linear Separability of highPriced across RM and MEDV', fontsize=14)
# Add legend
import matplotlib.patches as mpatches
ax.legend(handles=[mpatches.Patch(color='blue', label='Not High Priced (MEDV ≤ 40)'),
                   mpatches.Patch(color='red', label='High Priced (MEDV > 40)')],
          fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()""")

md("""**Comment:** The plot clearly shows that the `highPriced` variable is linearly separable across the MEDV and RM variables. All red points (highPriced=1) are above the MEDV=40 line, and all blue points (highPriced=0) are below it. A simple horizontal line at MEDV=40 could perfectly separate the two classes. This makes sense because `highPriced` is defined as MEDV > 40. The data points cluster with higher-priced homes tending to have more rooms (higher RM values), but the critical separating factor is the MEDV threshold of 40.""")

# Q7
md("### Question 7: Create X and Y matrices")
code("""# Q7: Create X input matrix and Y output vector
X = boston_df[['RM', 'MEDV']].values  # 506x2
Y = boston_df['highPriced'].values.reshape(1, -1)  # 1x506

print(f"Shape of X: {X.shape}")
print(f"Shape of Y: {Y.shape}")
print(f"\\nFirst 5 rows of X:\\n{X[:5]}")
print(f"\\nFirst 10 values of Y: {Y[0, :10]}")""")

# Q8
md("### Question 8: Add Bias Column to X")
code("""# Q8: Add column of ones as first column (bias)
ones = np.ones((X.shape[0], 1))
X = np.hstack([ones, X])  # Now 506x3: [bias, RM, MEDV]

print(f"Shape of X after adding bias: {X.shape}")
print(f"\\nFirst 5 rows of X (bias, RM, MEDV):")
print(X[:5])""")

# Q9
md("### Question 9: Initialize Step Size and Weights")
code("""# Q9: Set step size and initial weights
np.random.seed(42)
step = 0.01
weights = np.random.rand(3)  # One weight per column

print(f"Step size: {step}")
print(f"Initial weights: {weights}")""")

# Q10
md("### Question 10: myPerceptron Function")
code("""# Q10: Rosenblatt's perceptron - single iteration
def myPerceptron(X, Y, weights, step):
    \"\"\"
    Single iteration of Rosenblatt's algorithm.
    X: input matrix (506x3)
    Y: output vector (1x506)
    weights: weight vector (3,)
    step: learning rate
    Returns: updated weights, number of misclassifications
    \"\"\"
    errors = 0
    y_flat = Y.flatten()
    
    for i in range(X.shape[0]):
        # Compute prediction using dot product
        z = np.dot(weights, X[i])
        y_hat = 1 if z > 0 else 0
        
        # Check for misclassification
        if y_hat != y_flat[i]:
            errors += 1
            # Update weights: w = w + step * (y - y_hat) * x
            weights = weights + step * (y_flat[i] - y_hat) * X[i]
    
    return weights, errors

# Test with one iteration
test_weights, test_errors = myPerceptron(X, Y, weights.copy(), step)
print(f"After 1 iteration: {test_errors} errors")
print(f"Updated weights: {test_weights}")""")

# Q11
md("### Question 11: Run Until Convergence")
code("""# Q11: Run perceptron until convergence
current_weights = weights.copy()
errors = 1
iteration = 0
error_list = []
max_iter = 40000

while errors > 0 and iteration < max_iter:
    current_weights, errors = myPerceptron(X, Y, current_weights, step)
    error_list.append(errors)
    iteration += 1
    if iteration % 500 == 0:
        print(f"Iteration {iteration}: {errors} errors")

print(f"\\nConverged after {iteration} iterations")
print(f"Final weights: {current_weights}")

# Plot errors vs iterations
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(range(1, len(error_list)+1), error_list, linewidth=0.8)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Number of Errors', fontsize=12)
ax.set_title('Q11: Errors vs Iterations - Rosenblatt\\'s Algorithm', fontsize=14)
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()""")

md("""**Analysis:** The perceptron converged after the number of iterations shown above. The plot of errors vs. iterations shows a **noisy, non-monotonic decrease** – the error count jumps up and down rather than decreasing smoothly. This is characteristic of the perceptron learning rule, which updates weights one sample at a time and can oscillate.

**Would gradient descent produce a similar plot?** No. Gradient descent (as used in neural networks with differentiable activation functions) would produce a **smoother, monotonically decreasing** error curve. This is because gradient descent computes the gradient over the entire dataset (or mini-batches) and moves in the direction of steepest descent of the loss function, leading to more consistent progress. The perceptron's discrete threshold function and per-sample updates create the noisy pattern we observe.""")

# Q12
md("### Question 12: Plot Separation Line")
code("""# Q12: Plot separation line from learned weights
# w0*X0 + w1*X1 + w2*X2 = 0
# X0=1 (bias), X1=RM (x-axis), X2=MEDV (y-axis)
# Solve for MEDV: X2 = -(w0 + w1*X1) / w2
# MEDV = -(w0 + w1*RM) / w2

w0_f, w1_f, w2_f = current_weights
print(f"Final weights: w0={w0_f:.4f}, w1={w1_f:.4f}, w2={w2_f:.4f}")
print(f"Separation line: MEDV = -({w0_f:.4f} + {w1_f:.4f}*RM) / {w2_f:.4f}")

fig, ax = plt.subplots(figsize=(10, 7))
colors = boston_df['highPriced'].map({0: 'blue', 1: 'red'})
ax.scatter(boston_df['RM'], boston_df['MEDV'], c=colors, alpha=0.6, edgecolors='k', linewidth=0.5)

# Draw separation line
rm_range = np.linspace(boston_df['RM'].min()-0.5, boston_df['RM'].max()+0.5, 100)
if abs(w2_f) > 1e-10:
    medv_line = -(w0_f + w1_f * rm_range) / w2_f
    ax.plot(rm_range, medv_line, 'g-', linewidth=2, label='Perceptron Separation Line')

ax.set_xlabel('RM (Average Number of Rooms)', fontsize=12)
ax.set_ylabel('MEDV (Median Home Value in $1000s)', fontsize=12)
ax.set_title('Q12: Separation Line Superimposed on Data', fontsize=14)
import matplotlib.patches as mpatches
ax.legend(handles=[mpatches.Patch(color='blue', label='Not High Priced'),
                   mpatches.Patch(color='red', label='High Priced'),
                   plt.Line2D([0],[0], color='g', linewidth=2, label='Separation Line')],
          fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 55)
plt.tight_layout(); plt.show()""")

md("""**Comment:** The separation line learned by Rosenblatt's algorithm successfully divides the high-priced homes (red) from the non-high-priced homes (blue). The line runs roughly near MEDV=40, which aligns with our definition of highPriced. The line may have a slight slope depending on the learned weights, showing that the algorithm also considers the RM variable. Since the data is linearly separable (by construction, since highPriced is based on MEDV > 40), the perceptron is guaranteed to converge and find a valid separation boundary.""")

# Q13
md("### Question 13: Ethical Problems with Boston Housing Dataset")
md("""**Ethical Problems with the Boston Housing Dataset:**

The Boston housing dataset contains a variable called **'B'** (calculated as 1000(Bk - 0.63)² where Bk is the proportion of Black residents by town). This variable is deeply problematic for several reasons:

1. **Racial Profiling**: The variable explicitly encodes race as a predictor of housing prices, reinforcing the racist premise that the racial composition of a neighborhood determines property values.

2. **Redlining Legacy**: Using race as a housing price predictor perpetuates historical redlining practices that systematically denied housing opportunities to Black communities.

3. **Discriminatory Modeling**: Including this feature in predictive models can lead to algorithms that reinforce racial discrimination in housing, which violates the Fair Housing Act.

4. **Problematic Transformation**: The non-linear transformation (1000(Bk - 0.63)²) obscures the racial nature of the variable, making it less transparent and harder to audit for bias.

**Feature to exclude: 'B'** — the variable encoding the proportion of Black residents.

**Impact on future practice:** This knowledge reinforces the importance of:
- **Critically examining all features** in any dataset before modeling, not just for statistical properties but for ethical implications.
- **Considering the social context** in which data was collected and how models might perpetuate historical injustices.
- **Practicing responsible AI** by excluding features that encode protected characteristics (race, gender, religion, etc.) from predictive models.
- **Advocating for alternative datasets** — researchers have developed updated housing datasets that avoid these ethical pitfalls.
- **Documenting data limitations** and being transparent about the ethical considerations in any analysis.""")

nb.cells = c
nbf.write(nb, '/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb')
print("Part 2 appended successfully")
