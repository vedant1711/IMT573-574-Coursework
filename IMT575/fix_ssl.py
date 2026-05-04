import nbformat as nbf
nb = nbf.read('/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb', as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code' and 'fetch_openml' in cell.source:
        cell.source = cell.source.replace(
            'from sklearn.datasets import fetch_openml',
            'import ssl\nssl._create_default_https_context = ssl._create_unverified_context\nfrom sklearn.datasets import fetch_openml'
        )
        break  # Only first occurrence needs the fix

nbf.write(nb, '/Users/vedantsomani/STLP Mac Projects/UW/IMT573, 574/IMT575/IMT_575_HW2.ipynb')
print("SSL fix added")
