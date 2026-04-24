# ИСПРАВЛЕННАЯ ВЕРСИЯ ПОД ВАРИАНТ 3!

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
import pandas as pd
from sklearn.cluster import KMeans
from collections import Counter
import seaborn as sns
from sklearn.preprocessing import LabelEncoder


np.random.seed(42)
n_samples = 200

# Первый параметр: диапазон [0; 1]
param1 = np.random.uniform(0, 1, n_samples)

# Второй параметр: диапазон [-2; 2)
param2 = np.random.uniform(-2, 2, n_samples)

# Третий параметр: "да" или "нет"
param3_text = np.random.choice(['да', 'нет'], n_samples)
le = LabelEncoder()
param3 = le.fit_transform(param3_text)  # 'нет' -> 0, 'да' -> 1

df = pd.DataFrame({
    'var1': param1, 
    'var2': param2, 
    'var3': param3
})

print(df.head(2))
plt.clf()

inertias = []
k_range = range(1,11)
for k in k_range:
    model = KMeans(n_clusters=k, random_state=0, n_init='auto')
    model.fit(df[['var1', 'var2', 'var3']])  # используем все три параметра
    inertias.append(model.inertia_)

fig, ax = plt.subplots()
ax.plot(list(k_range), inertias, marker='o')
ax.set_xlabel('Number of clusters(k)')
ax.set_ylabel('Inertia')
ax.set_title('Elbow Method')
plt.savefig('2.png')
plt.clf()

kmeans = KMeans(n_clusters=4, random_state=0, n_init="auto", init="k-means++").fit(df[['var1', 'var2', 'var3']])

print(kmeans.labels_)
print(kmeans.cluster_centers_)
print(kmeans.inertia_)
print(kmeans.n_iter_)

print(Counter(kmeans.labels_))

# Визуализация (по первым двум параметрам, цвет = кластер)
sns.scatterplot(data=df, x='var1', y='var2', hue=kmeans.labels_)
plt.savefig("3.png")
plt.clf()

sns.scatterplot(data=df, x='var1', y='var2', hue=kmeans.labels_)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], marker="X", s=80, label="centroids", c="r")
plt.savefig("4.png")