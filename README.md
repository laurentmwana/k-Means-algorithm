# Algorithme de Nuée Dynamique (K-Means)

Ce document explique l'algorithme de la **nuée dynamique** (appelé aussi **k-means**) ainsi que son implémentation en Python et un exemple d'utilisation avec des entrées utilisateur.

---

## 📌 Introduction

L'algorithme de **nuée dynamique** est une méthode de classification non supervisée permettant de regrouper un ensemble de points en _k_ clusters (groupes), en fonction de leur proximité dans l'espace.

Cet algorithme est très utilisé en :

- segmentation de clients
- traitement d'images
- reconnaissance de formes
- analyse de données multidimensionnelles

---

## ⚙️ Principe de l'algorithme

L'algorithme k-means suit 4 étapes principales :

### 1. **Initialisation**

On choisit aléatoirement _k_ points parmi les données pour servir de centroïdes initiaux.

### 2. **Affectation**

Chaque point est affecté au centroïde le plus proche (distance euclidienne).

### 3. **Mise à jour des centroïdes**

Pour chaque cluster, on recalcule le centroïde en prenant la moyenne des points affectés.

### 4. **Convergence**

On répète les étapes jusqu'à ce que les centroïdes ne changent presque plus ou qu'on atteigne un nombre maximal d'itérations.

---

## 🧠 Formules importantes

### Distance euclidienne

Pour deux points (x=(x_1,x_2)) et (y=(y_1,y_2)) :

[
D(x, y) = \sqrt{(x_1 - y_1)^2 + (x_2 - y_2)^2}
]

### Nouveau centroïde

Pour un cluster (C_i) contenant les points (p_1, p_2, ..., p_n) :

[
centroid_i = \frac{1}{n} \sum_{k=1}^{n} p_k
]

---

## 🧩 Implémentation en Python (k-means from scratch)

```python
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
```

---

## 🔧 Script avec entrées utilisateur

Ce script permet d'entrer des points manuellement et de lancer la classification.

```python
# Nombre total de points
n = int(input("Nombre de points à entrer : "))

points = []
for i in range(n):
    print(f"Point {i+1} (format x y) : ")
    x, y = map(float, input().split())
    points.append([x, y])

data = np.array(points)

# Nombre de clusters
k = int(input("Nombre de clusters (k) : "))

centroids, clusters = kmeans(data, k)

print("\n=== Résultats ===")
print("Centroides :")
print(centroids)

print("\nAffectation des points :")
for i, c in enumerate(clusters):
    print(f"Point {data[i]} -> Cluster {c}")
```

---

## 🧪 Exemple de test

**Entrée :**

```
Nombre de points : 4
1 1
2 1
8 9
9 10
k = 2
```

**Résultat :**

```
Centroides :
[[1.5 1. ]
 [8.5 9.5]]

Affectation :
[1 1] -> Cluster 0
[2 1] -> Cluster 0
[8 9] -> Cluster 1
[9 10] -> Cluster 1
```

---

## 🎯 Conclusion

L'algorithme de nuée dynamique (k-means) est un moyen simple et efficace de regrouper des données. Il est facile à implémenter, rapide et adapté pour l'analyse exploratoire.
