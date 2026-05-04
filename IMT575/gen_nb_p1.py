import nbformat as nbf
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'display_name':'Python 3','language':'python','name':'python3'}
c = []
def md(s): c.append(nbf.v4.new_markdown_cell(s))
def code(s): c.append(nbf.v4.new_code_cell(s))

md("# Homework 2: Neural Networks\n## IMT 575: Scaling, Applications, and Ethics\n**Vedant Somani**")
md("---\n## Part 1: Perceptrons by Hand")
code("import numpy as np\nimport matplotlib.pyplot as plt\n%matplotlib inline")

# Q1
md("### Question 1: OR Function Perceptron\nGiven the perceptron with inputs X0 (bias=1), X1, X2 and threshold θ=0, we need weights to compute the OR function.\n\n| X1 | X2 | y |\n|----|----|----|  \n| 3  | 1  | 1 |\n| 0  | 1  | 1 |\n| 3  | 0  | 1 |\n| 0  | 0  | 0 |\n\nThe perceptron fires when: w0·X0 + w1·X1 + w2·X2 > θ = 0\n\nSince X0=1 (bias), we need: w0 + w1·X1 + w2·X2 > 0 for y=1 cases.\n\nLet's choose **w0 = -0.5, w1 = 1, w2 = 1**:\n- (3,1): -0.5 + 3 + 1 = 3.5 > 0 → y=1 ✓\n- (0,1): -0.5 + 0 + 1 = 0.5 > 0 → y=1 ✓\n- (3,0): -0.5 + 3 + 0 = 2.5 > 0 → y=1 ✓\n- (0,0): -0.5 + 0 + 0 = -0.5 ≤ 0 → y=0 ✓")

code("""# Q1: OR function perceptron
X1 = np.array([3, 0, 3, 0])
X2 = np.array([1, 1, 0, 0])
y = np.array([1, 1, 1, 0])
w0, w1, w2 = -0.5, 1, 1

# Verify
for i in range(4):
    val = w0*1 + w1*X1[i] + w2*X2[i]
    pred = 1 if val > 0 else 0
    print(f"X1={X1[i]}, X2={X2[i]}: w0 + w1*X1 + w2*X2 = {val:.1f} -> pred={pred}, actual={y[i]}")

print(f"\\nWeights: w0={w0}, w1={w1}, w2={w2}")

# Plot separation line: w0 + w1*X1 + w2*X2 = 0 => X2 = -(w0 + w1*X1)/w2
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['red' if yi == 0 else 'blue' for yi in y]
markers = ['o' if yi == 0 else 's' for yi in y]
for i in range(4):
    ax.scatter(X1[i], X2[i], c=colors[i], marker=markers[i], s=150, zorder=5,
               label=f'y={y[i]}' if i in [0,3] else '')

x_line = np.linspace(-1, 4, 100)
x2_line = -(w0 + w1 * x_line) / w2
ax.plot(x_line, x2_line, 'g--', linewidth=2, label='Separation line')
ax.set_xlabel('X1'); ax.set_ylabel('X2')
ax.set_title('Q1: OR Function - Separation Line')
ax.legend(); ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, 4); ax.set_ylim(-1, 2)
plt.tight_layout(); plt.show()""")

# Q2
md("""### Question 2: Bounds on w1 and w2 for OR (w0 = -1)

With w0 = -1, X0 = 1, θ = 0, the perceptron fires when: -1 + w1·X1 + w2·X2 > 0

From the four cases:
- **(0,0) → y=0**: -1 ≤ 0 ✓ (always satisfied, no constraint)
- **(0,1) → y=1**: -1 + w2 > 0 → **w2 > 1**
- **(3,0) → y=1**: -1 + 3·w1 > 0 → **w1 > 1/3**
- **(3,1) → y=1**: -1 + 3·w1 + w2 > 0 (already satisfied if above hold)

**Bounds:**
- **w1 > 1/3** (minimum is 1/3, no maximum)
- **w2 > 1** (minimum is 1, no maximum)""")

code("""# Q2: Verify bounds
print("Bounds for OR function with w0 = -1:")
print("w1 > 1/3 (minimum ~0.333, no maximum)")
print("w2 > 1 (minimum 1, no maximum)")
print()

# Verify with boundary values
for w1_test, w2_test in [(0.34, 1.01), (1, 2), (0.5, 1.5)]:
    print(f"Testing w1={w1_test}, w2={w2_test}:")
    for i in range(4):
        val = -1 + w1_test*X1[i] + w2_test*X2[i]
        pred = 1 if val > 0 else 0
        print(f"  X1={X1[i]}, X2={X2[i]}: val={val:.2f} -> pred={pred}, actual={y[i]}, {'✓' if pred==y[i] else '✗'}")
    print()""")

# Q3
md("""### Question 3: AND Function Perceptron

| X1 | X2 | y |
|----|----|----|
| 2  | 5  | 1 |
| 2  | 0  | 0 |
| 0  | 5  | 0 |
| 0  | 0  | 0 |

The perceptron fires when: w0 + w1·X1 + w2·X2 > 0

Let's choose **w0 = -3, w1 = 1, w2 = 0.5**:
- (2,5): -3 + 2 + 2.5 = 1.5 > 0 → y=1 ✓
- (2,0): -3 + 2 + 0 = -1 ≤ 0 → y=0 ✓
- (0,5): -3 + 0 + 2.5 = -0.5 ≤ 0 → y=0 ✓
- (0,0): -3 + 0 + 0 = -3 ≤ 0 → y=0 ✓""")

code("""# Q3: AND function perceptron
X1_and = np.array([2, 2, 0, 0])
X2_and = np.array([5, 0, 5, 0])
y_and = np.array([1, 0, 0, 0])
w0_and, w1_and, w2_and = -3, 1, 0.5

# Verify
for i in range(4):
    val = w0_and + w1_and*X1_and[i] + w2_and*X2_and[i]
    pred = 1 if val > 0 else 0
    print(f"X1={X1_and[i]}, X2={X2_and[i]}: val={val:.1f} -> pred={pred}, actual={y_and[i]}")

print(f"\\nWeights: w0={w0_and}, w1={w1_and}, w2={w2_and}")

# Plot
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['red' if yi == 0 else 'blue' for yi in y_and]
markers = ['o' if yi == 0 else 's' for yi in y_and]
for i in range(4):
    ax.scatter(X1_and[i], X2_and[i], c=colors[i], marker=markers[i], s=150, zorder=5,
               label=f'y={y_and[i]}' if i in [0,3] else '')

x_line = np.linspace(-1, 4, 100)
x2_line = -(w0_and + w1_and * x_line) / w2_and
ax.plot(x_line, x2_line, 'g--', linewidth=2, label='Separation line')
ax.set_xlabel('X1'); ax.set_ylabel('X2')
ax.set_title('Q3: AND Function - Separation Line')
ax.legend(); ax.grid(True, alpha=0.3)
ax.set_xlim(-0.5, 3); ax.set_ylim(-1, 7)
plt.tight_layout(); plt.show()""")

# Q4
md("""### Question 4: Bounds on w1 and w2 for AND (w0 = -1)

With w0 = -1, X0 = 1, θ = 0:

From the four cases:
- **(0,0) → y=0**: -1 ≤ 0 ✓ (always satisfied)
- **(2,0) → y=0**: -1 + 2·w1 ≤ 0 → **w1 ≤ 1/2**
- **(0,5) → y=0**: -1 + 5·w2 ≤ 0 → **w2 ≤ 1/5**
- **(2,5) → y=1**: -1 + 2·w1 + 5·w2 > 0 → **2·w1 + 5·w2 > 1**

**Bounds:**
- **w1 ≤ 1/2** (maximum is 0.5); minimum must satisfy 2·w1 + 5·w2 > 1
- **w2 ≤ 1/5** (maximum is 0.2); minimum must satisfy 2·w1 + 5·w2 > 1
- Additionally, both w1 and w2 must be positive (since only the (2,5) case should fire)
- **w1 must be > 0** and **w2 must be > 0** for the constraints to hold together""")

code("""# Q4: Verify bounds
print("Bounds for AND function with w0 = -1:")
print("w1 <= 1/2 = 0.5 (maximum)")
print("w2 <= 1/5 = 0.2 (maximum)")
print("2*w1 + 5*w2 > 1 (joint constraint)")
print()
# Test boundary: w1=0.5, w2=0.2 -> 2(0.5)+5(0.2)=1+1=2>1 ✓
for w1_t, w2_t in [(0.4, 0.15), (0.5, 0.2), (0.3, 0.1)]:
    print(f"Testing w1={w1_t}, w2={w2_t} (2w1+5w2={2*w1_t+5*w2_t:.2f}):")
    ok = True
    for i in range(4):
        val = -1 + w1_t*X1_and[i] + w2_t*X2_and[i]
        pred = 1 if val > 0 else 0
        match = pred == y_and[i]
        if not match: ok = False
        print(f"  X1={X1_and[i]}, X2={X2_and[i]}: val={val:.2f} -> pred={pred}, actual={y_and[i]}, {'✓' if match else '✗'}")
    print(f"  Overall: {'PASS' if ok else 'FAIL'}\\n")""")

# Q5
md("""### Question 5: XOR with Multi-Layer Perceptron

The MLP has 2 inputs (X1, X2), 2 hidden nodes with thresholds θ1, θ2, and 1 output node with threshold θ3. No bias. w1=w2=w3=w4=1 are given.

XOR truth table:

| X1 | X2 | y |
|----|----|----|
| 1  | 1  | 0 |
| 1  | 0  | 1 |
| 0  | 1  | 1 |
| 0  | 0  | 0 |

**Architecture:** X1→(w1)→H1, X2→(w2)→H1, X1→(w3)→H2, X2→(w4)→H2, H1→(w5)→Out, H2→(w6)→Out

With w1=w2=w3=w4=1:
- H1 input = X1 + X2 (fires if X1+X2 ≥ θ1)
- H2 input = X1 + X2 (fires if X1+X2 ≥ θ2)

**Solution:** Set **w5=1, w6=-1, θ1=0.5, θ2=1.5, θ3=0.5**

- H1 fires when X1+X2 ≥ 0.5 (i.e., at least one input is 1) → OR gate
- H2 fires when X1+X2 ≥ 1.5 (i.e., both inputs are 1) → AND gate
- Output = w5·H1 + w6·H2 = H1 - H2, fires when ≥ θ3=0.5 → XOR = OR AND NOT AND""")

code("""# Q5: XOR MLP verification
w1=w2=w3=w4=1; w5=1; w6=-1; theta1=0.5; theta2=1.5; theta3=0.5

print("XOR MLP Verification:")
print(f"Weights: w1=w2=w3=w4=1, w5={w5}, w6={w6}")
print(f"Thresholds: θ1={theta1}, θ2={theta2}, θ3={theta3}")
print("-" * 60)
print(f"{'X1':>3} {'X2':>3} {'H1_in':>6} {'H1':>3} {'H2_in':>6} {'H2':>3} {'Out_in':>7} {'y_pred':>6} {'y_act':>5}")
print("-" * 60)

xor_inputs = [(1,1,0),(1,0,1),(0,1,1),(0,0,0)]
all_correct = True
for x1,x2,y_true in xor_inputs:
    h1_in = w1*x1 + w2*x2
    h1 = 1 if h1_in >= theta1 else 0
    h2_in = w3*x1 + w4*x2
    h2 = 1 if h2_in >= theta2 else 0
    out_in = w5*h1 + w6*h2
    y_pred = 1 if out_in >= theta3 else 0
    ok = '✓' if y_pred == y_true else '✗'
    if y_pred != y_true: all_correct = False
    print(f"{x1:>3} {x2:>3} {h1_in:>6.1f} {h1:>3} {h2_in:>6.1f} {h2:>3} {out_in:>7.1f} {y_pred:>6} {y_true:>5}  {ok}")

print(f"\\nAll correct: {all_correct}")
print("\\nExplanation: H1 acts as OR gate (θ1=0.5), H2 acts as AND gate (θ2=1.5)")
print("Output computes OR - AND with threshold 0.5, which gives XOR.")""")

nb.cells = c
nbf.write(nb, '/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb')
print("Part 1 written successfully")
