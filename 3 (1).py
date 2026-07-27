import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 5, 50)
y = np.linspace(0, 5, 50)

X, Y = np.meshgrid(x, y)
Z = np.sin(X) * np.cos(Y)

plt.contour(X, Y, Z)
plt.title("Contour Plot")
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

def a_star(start, goal):
    open_list = [(start, 0)]
    visited = []
    parent = {start: None}

    while open_list:
        node, cost = min(open_list, key=lambda x: x[1] + heuristic[x[0]])
        open_list.remove((node, cost))
        visited.append(node)

        if node == goal:
            path = []
            curr = goal

            while curr:
                path.append(curr)
                curr = parent[curr]

            path.reverse()
            return path, cost

        for neighbor, edge_cost in graph[node]:
            if neighbor not in visited:
                parent[neighbor] = node
                open_list.append((neighbor, cost + edge_cost))

    return None

result = a_star('A', 'G')

if result:
    print("Path:", result[0])
    print("Cost:", result[1])
else:
    print("Path does not exist!")