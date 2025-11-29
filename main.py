import random
import numpy as np

def kmeans(data, k, max_iter=100):
    indices = random.sample(range(len(data)), k)
    centroids = data[indices]

    for _ in range(max_iter):
        distances = np.linalg.norm(data[:, None] - centroids[None, :], axis=2)
        clusters = np.argmin(distances, axis=1)

        new_centroids = np.array([
            data[clusters == i].mean(axis=0) if np.any(clusters == i) else centroids[i]
            for i in range(k)
        ])

        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return centroids, clusters


# ---- Programme principal avec input ----
points = []
n = int(input("Combien de points veux-tu entrer ? "))

for i in range(n):
    x = float(input(f"Point {i+1} -> x: "))
    y = float(input(f"Point {i+1} -> y: "))
    points.append([x, y])

k = int(input("Nombre de clusters (k) : "))

data = np.array(points)
centroids, clusters = kmeans(data, k)

print("\n--- Résultats ---")
print("Centroides finaux :")
print(centroids)

print("\nAffectation des points :")
for i, c in enumerate(clusters):
    print(f"Point {points[i]} -> Cluster {c}")
