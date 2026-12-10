import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X, y = make_classification(
    n_samples=200,
    n_features=20,
    n_informative=5,
    n_redundant=2,
    random_state=42
)

gene_names = [f"Gene_{i+1}" for i in range(X.shape[1])]
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def fitness(chromosome):
    selected = np.where(chromosome == 1)[0]
    if len(selected) == 0:
        return 0

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train[:, selected], y_train)
    predictions = model.predict(X_test[:, selected])
    accuracy = accuracy_score(y_test, predictions)
    return accuracy - 0.01 * len(selected)

population_size = 20
num_genes = X.shape[1]

np.random.seed(42)
population = np.random.randint(
    0, 2, (population_size, num_genes)
)

for generation in range(30):
    scores = np.array([fitness(c) for c in population])
    best = population[np.argmax(scores)].copy()
    new_population = [best]

    while len(new_population) < population_size:
        parents = population[np.argsort(scores)[-2:]]
        point = np.random.randint(1, num_genes)
        child = np.concatenate([
            parents[0][:point],
            parents[1][point:]
        ])

        if np.random.rand() < 0.2:
            index = np.random.randint(num_genes)
            child[index] = 1 - child[index]

        new_population.append(child)

    population = np.array(new_population)

final_scores = np.array([fitness(c) for c in population])
best_index = np.argmax(final_scores)
best_solution = population[best_index]
best_score = final_scores[best_index]

selected_genes = [
    gene_names[i]
    for i in range(num_genes)
    if best_solution[i] == 1
]

selected = np.where(best_solution == 1)[0]
model = LogisticRegression(max_iter=1000)
model.fit(X_train[:, selected], y_train)
predictions = model.predict(X_test[:, selected])
accuracy = accuracy_score(y_test, predictions)

print("\n========== FINAL RESULTS ==========")
print("\nSelected Potential Biomarkers:")
for gene in selected_genes:
    print(gene)

print("\nBest Fitness Score:", round(best_score, 4))
print("Fitness Percentage:", round(best_score * 100, 2),
      "%")
print("\nClassification Accuracy:", round(accuracy * 100,
      2), "%")
print("\n===================================")
