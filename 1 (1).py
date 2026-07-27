import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(0)
data = pd.DataFrame(np.random.rand(100, 5), columns=['A','B','C','D','E'])

plt.scatter(data['A'], data['B'])
plt.xlabel('A')
plt.ylabel('B')
plt.title('Scatter Plot')
plt.show()

def objective(x):
    return -(x - 5) ** 2 + 25

current = 0
iteration = 1

while True:
    left = current - 1
    right = current + 1

    best_neighbor = current

    if objective(left) > objective(best_neighbor):
        best_neighbor = left

    if objective(right) > objective(best_neighbor):
        best_neighbor = right

    print(f"Iteration {iteration}: x = {current}, f(x) = {objective(current)}")

    # Stop if no improvement
    if best_neighbor == current:
        break

    current = best_neighbor
    iteration += 1

print("\nFinal Solution:")
print("Best Solution:", current)
print("Maximum Value:", objective(current))