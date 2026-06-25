# 32 - Decision Tree делит данные на группы по условиям, а Logistic Regression строит разделяющую плоскость (линию) и считает вероятность.
# 33 - Decision Tree строит правила, а KNN просто ищет соседей. KNN не создает модель, он просто сравнивает новый объект с уже известными.
# 34 - Если дерево не ограничивать, оно может переобучиться — построить правила под каждый объект обучающей выборки. Тогда на трейне точность будет 100%, а на тесте — низкая.
# 35 - Если не указать max_depth, дерево будет расти до тех пор, пока все листья не станут чистыми или в них не останется меньше min_samples_split объектов. Это почти всегда ведет к переобучению.
# 36 - n_estimators — количество деревьев в лесу.
# 37 - Random Forest называется ансамблевой моделью, потому что он объединяет несколько моделей (деревьев решений) для получения одного итогового результата.
# 38 - Random Forest обычно стабильнее одного дерева, так как он усредняет их ответы (или выбирает большинством голосов). Ошибки отдельных деревьев компенсируют друг друга.
# 39 - Accuracy может обманывать при дисбалансе классов.
# 40 - Precision важен, когда высока цена ложного срабатывания (FP).
# 41 - Recall важен, когда критично пропустить объект (FN).

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1
data = {
    "hours": [
        1, 2, 2, 3, 4, 5, 6, 7, 8, 9,
        3, 6, 5, 7, 9, 10, 1, 4, 6, 9,
        2, 3, 4, 5, 6, 7, 8, 2, 10, 1,
        3, 4, 5, 6, 7, 8, 9, 10, 2, 3,
        4, 5, 6, 7, 8, 9, 10, 1, 2, 3,
        4, 5, 6, 7, 8, 9, 10, 2, 5, 7
    ],
    "attendance": [
        40, 50, 55, 60, 65, 75, 80, 85, 90, 95,
        58, 78, 82, 88, 91, 96, 35, 62, 79, 94,
        80, 45, 90, 50, 60, 70, 55, 92, 65, 88,
        52, 68, 73, 81, 86, 89, 93, 97, 48, 66,
        72, 77, 83, 87, 90, 92, 98, 38, 57, 63,
        69, 74, 84, 86, 91, 95, 99, 54, 71, 76
    ],
    "tasks": [
        1, 2, 3, 3, 5, 6, 7, 8, 10, 12,
        4, 7, 8, 9, 11, 13, 1, 5, 8, 12,
        6, 2, 4, 9, 3, 5, 6, 1, 7, 4,
        3, 5, 6, 7, 8, 9, 10, 12, 2, 4,
        6, 7, 8, 9, 10, 11, 13, 2, 3, 5,
        6, 7, 8, 9, 10, 12, 14, 4, 5, 7
    ],
    "passed": [
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 0, 0, 1, 1,
        1, 0, 1, 1, 0, 1, 0, 0, 1, 0,
        0, 0, 1, 1, 1, 1, 1, 1, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
        0, 1, 1, 1, 1, 1, 1, 0, 0, 1
    ]
}

df = pd.DataFrame(data)

print(df.head())
print(df.shape)
print(df["passed"].value_counts())

# 2, 3
X = df[["hours", "tasks", "attendance"]]
y = df["passed"]

# 4
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 5
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

# 7
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled, y_train)

tree_model = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_model.fit(X_train, y_train)

forest_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
forest_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test_scaled)
knn_pred = knn_model.predict(X_test_scaled)
tree_pred = tree_model.predict(X_test)
forest_pred = forest_model.predict(X_test)

# 8
print("LOGISTIC REGRESSION")
print(accuracy_score(y_test, log_pred))
print(precision_score(y_test, log_pred))
print(recall_score(y_test, log_pred))
print(f1_score(y_test, log_pred))
print(confusion_matrix(y_test, log_pred))
print(classification_report(y_test, log_pred))

print("KNN")
print(accuracy_score(y_test, knn_pred))
print(precision_score(y_test, knn_pred))
print(recall_score(y_test, knn_pred))
print(f1_score(y_test, knn_pred))
print(confusion_matrix(y_test, knn_pred))
print(classification_report(y_test, knn_pred))

print("DECISION TREE")
print(accuracy_score(y_test, tree_pred))
print(precision_score(y_test, tree_pred))
print(recall_score(y_test, tree_pred))
print(f1_score(y_test, tree_pred))
print(confusion_matrix(y_test, tree_pred))
print(classification_report(y_test, tree_pred))

print("RANDOM FOREST")
print(accuracy_score(y_test, forest_pred))
print(precision_score(y_test, forest_pred))
print(recall_score(y_test, forest_pred))
print(f1_score(y_test, forest_pred))
print(confusion_matrix(y_test, forest_pred))
print(classification_report(y_test, forest_pred))

# 9
comparison = pd.DataFrame({
    "Метрика": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Logistic Regression": [
        accuracy_score(y_test, log_pred),
        precision_score(y_test, log_pred),
        recall_score(y_test, log_pred),
        f1_score(y_test, log_pred)
    ],
    "KNN": [
        accuracy_score(y_test, knn_pred),
        precision_score(y_test, knn_pred),
        recall_score(y_test, knn_pred),
        f1_score(y_test, knn_pred)
    ],
    "Decision Tree": [
        accuracy_score(y_test, tree_pred),
        precision_score(y_test, tree_pred),
        recall_score(y_test, tree_pred),
        f1_score(y_test, tree_pred)
    ],
    "Random Forest": [
        accuracy_score(y_test, forest_pred),
        precision_score(y_test, forest_pred),
        recall_score(y_test, forest_pred),
        f1_score(y_test, forest_pred)
    ]
})

print(comparison)

# 10
log_f1 = f1_score(y_test, log_pred)
knn_f1 = f1_score(y_test, knn_pred)
tree_f1 = f1_score(y_test, tree_pred)
forest_f1 = f1_score(y_test, forest_pred)

best_f1 = max(log_f1, knn_f1, tree_f1, forest_f1)

if best_f1 == forest_f1:
    print("Random Forest")
elif best_f1 == log_f1:
    print("Logistic Regression")
elif best_f1 == tree_f1:
    print("Decision Tree")
else:
    print("KNN")