import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer

data_binary = load_breast_cancer()
X_binary = pd.DataFrame(data_binary.data, columns=data_binary.feature_names)
y_binary = pd.Series(data_binary.target, name="target")

print("Binary Dataset Target Classes:", y_binary.unique())
print("Number of classes:", len(y_binary.unique()))
if len(y_binary.unique()) == 2:
    print("This is a Binary Classification problem.\n")
else:
    print("This is a Multi-class Classification problem.\n")

data_multi = load_iris()
X_multi = pd.DataFrame(data_multi.data, columns=data_multi.feature_names)
y_multi = pd.Series(data_multi.target, name="target")

print("Multi-class Dataset Target Classes:", y_multi.unique())
print("Number of classes:", len(y_multi.unique()))
if len(y_multi.unique()) == 2:
    print("This is a Binary Classification problem.")
else:
    print("This is a Multi-class Classification problem.")
