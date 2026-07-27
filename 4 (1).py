import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(0)
data = pd.DataFrame(np.random.rand(100, 5), columns=['A','B','C','D','E'])

corr = data.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Heatmap")
plt.show()

def minimax(depth, node, maximizing, values):

    if depth == 3:
        return values[node]
    
    if maximizing:
        return max(
            minimax(depth + 1, node * 2, False, values),
            minimax(depth + 1, node * 2 + 1, False, values)
        )
    else:
        return min(
            minimax(depth + 1, node * 2, True, values),
            minimax(depth + 1, node * 2 + 1, True, values)
        )

values = [3, 5, 2, 9, 12, 5, 23, 23]
result = minimax(0, 0, True, values)
print("Optimal Value:", result)