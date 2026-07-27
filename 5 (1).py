import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(0)
data = pd.DataFrame(np.random.rand(100, 5), columns=['A','B','C','D','E'])

sns.boxplot(data)
plt.title("Box Plot")
plt.show()

def alphabeta(depth, node, maximizingPlayer, values, alpha, beta):

    if depth == 3:
        return values[node]

    if maximizingPlayer:
        best = float('-inf')
        for i in range(2):
            val = alphabeta(depth + 1, node * 2 + i, False, values, alpha, beta)
            best = max(best, val)
            alpha = max(alpha, best)

            if beta <= alpha:
                break
        return best

    else:
        best = float('inf')
        for i in range(2):
            val = alphabeta(depth + 1, node * 2 + i, True, values, alpha, beta)
            best = min(best, val)
            beta = min(beta, best)

            if beta <= alpha:
                break
        return best


values = [3, 5, 2, 9, 12, 5, 23, 23]
result = alphabeta(0, 0, True, values, float('-inf'), float('inf'))
print("Optimal Value:", result)