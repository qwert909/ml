import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram

iris = load_iris()
data = iris.data[:6]

print("Proximity Matrix:")
pm = squareform(pdist(data))
print(pm)

dendrogram(linkage(data, method='single'))
plt.title("Single Linkage Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()

dendrogram(linkage(data, method='complete'))
plt.title("Complete Linkage Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()
