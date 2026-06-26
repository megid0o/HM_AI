# 1. Что такое искусственный нейрон?
# Математическая функция, которая принимает входные сигналы, умножает их на веса, складывает, добавляет смещение (bias) и пропускает через функцию активации.
# 2. Что такое вес в нейроне?
# Параметр, который показывает важность или силу влияния конкретного признака на итоговый ответ нейрона.
# 3. Что такое bias?
# Коэффициент смещения, который позволяет сдвигать график функции активации влево или вправо, чтобы модель лучше подстраивалась под данные.
# 4. Что такое функция активации?
# Функция, которая определяет выходное значение нейрона на основе полученной суммы входов и вносит в модель нелинейность.
# 5. Чем ReLU отличается от step function?
# Step function выдает только 0 или 1 по жесткому порогу, а ReLU зануляет только отрицательные значения, оставляя положительные без изменений.
# 6. Что такое loss?
# Функция потерь (ошибка), которая показывает, насколько сильно предсказания нейросети отличаются от реальных правильных ответов.
# 7. Что такое epoch?
# Один полный цикл прохода всех обучающих данных через нейронную сеть в процессе обучения.
# 8. Что такое learning rate?
# Скорость обучения — параметр, определяющий размер шага, с которым модель корректирует свои веса при оптимизации.
# 9. Почему изображение 8x8 превращается в 64 признака?
# Потому что двумерная матрица пикселей вытягивается в один плоский одномерный вектор (8 строк умножаются на 8 столбцов).
# 10. Почему нейронная сеть не всегда лучше классических моделей?
# Для простых или маленьких табличных датасетов классические модели работают быстрее, требуют меньше ресурсов и не переобучаются так сильно, как нейросети.
# 11. Почему CNN является следующим логичным шагом после MLP?
# MLP теряет пространственную связь между пикселями, вытягивая их в строку, а CNN сохраняет двумерную структуру и ищет локальные паттерны при помощи фильтров.


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# #1
digits = load_digits()
print(digits.data.shape)
print(digits.images.shape)
print(digits.target.shape)

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Label: {digits.target[i]}")
    plt.axis("off")
plt.show()

X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

nn_model = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", max_iter=500, random_state=42)
nn_model.fit(X_train_scaled, y_train)
nn_predictions = nn_model.predict(X_test_scaled)

print("LOG")
print(accuracy_score(y_test, nn_predictions))
print(classification_report(y_test, nn_predictions))

# #2
hidden_sizes = [(32,), (64,), (128,)]
for size in hidden_sizes:
    model = MLPClassifier(hidden_layer_sizes=size, activation="relu", max_iter=500, random_state=42)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    print(f"Size {size}: {accuracy_score(y_test, preds)}")

# #3
model_deep = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", max_iter=500, random_state=42)
model_deep.fit(X_train_scaled, y_train)
preds_deep = model_deep.predict(X_test_scaled)
print(f"Deep size (64, 32): {accuracy_score(y_test, preds_deep)}")

# #4
cm = confusion_matrix(y_test, nn_predictions)
print(cm)

wrong_indexes = np.where(y_test != nn_predictions)[0]
plt.figure(figsize=(10, 4))
for i, idx in enumerate(wrong_indexes[:10]):
    if i < len(wrong_indexes):
        plt.subplot(2, 5, i + 1)
        plt.imshow(X_test[idx].reshape(8, 8), cmap="gray")
        plt.title(f"T: {y_test[idx]} P: {nn_predictions[idx]}")
        plt.axis("off")
plt.show()