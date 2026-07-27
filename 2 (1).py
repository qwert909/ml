import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

x = np.linspace(0, 5, 50)
y = np.linspace(0, 5, 50)

X, Y = np.meshgrid(x, y)
Z = np.sin(X) * np.cos(Y)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z)

ax.set_title("3D Surface Plot")
plt.show()

graph = {
    'A': [('B',11), ('C',14), ('D',7)],
    'B': [('E',15)],
    'C': [('F',10)],
    'D': [],
    'E': [('G',9)],
    'F': [('G',20)],
    'G': []
}

heuristic = {
    'A':40,
    'B':30,
    'C':20,
    'D':35,
    'E':10,
    'F':15,
    'G':0
}

def best_first_search(start, goal):
    open_list = [(start, 0)]
    visited = []

    while open_list:
        node, cost = min(open_list, key=lambda x: heuristic[x[0]])
        open_list.remove((node, cost))
        visited.append(node)#only nodes

        if node == goal:
            return visited,cost

        for neighbor, edge_cost in graph[node]:
            if neighbor not in visited:
                open_list.append((neighbor, cost + edge_cost))
    return None

result=best_first_search('A', 'G')
if result :
    print("Traversal:", result[0])
    print("Total Cost:", result[1])
else :
    print("Path does not exist!")