# Обязательные выводы по изображениям (Портрет, Здание, Предмет):
# 67 - Sobel лучше всего нашёл резкие, высококонтрастные перепады яркости и чёткие контуры объектов.
# 68 - На Sobel X лучше всего видны вертикальные границы (овалы лиц, колонны, углы стен, вертикальные рамы окон).
# 69 - На Sobel Y лучше всего видны горизонтальные границы (линии глаз и губ, крыши, этажи, плоскость стола).
# 70 - Sobel сработал плохо на однотонных поверхностях (гладкая кожа, чистое небо, плоский фон), где нет изменений яркости.
# 71 - После GaussianBlur исчез мелкий цифровой шум, текстуры (поры кожи, листва, шероховатость асфальта).
# 72 - Да, шума стало значительно меньше, границы стали более сглаженными и чистыми.
# 73 - Лучше всего для Sobel подходит фото здания/улицы, так как городская архитектура полна чётких геометрических линий.
# 74 - Поиск границ важен для Computer Vision, так как контуры помогают понять форму объекта и отделить его от фона.
# Финальный общий вывод:
# Изображение для компьютера является матрицей чисел, где каждый пиксель хранит интенсивность яркости или цвета. 
# Фильтр Собеля помогает находить границы объектов, математически вычисляя резкие перепады этой яркости по пикселям. 
# При этом фильтр Sobel X реагирует на изменения слева направо и выделяет вертикальные края, а Sobel Y — сверху вниз, выделяя горизонтальные. 
# Предварительное применение размытия GaussianBlur принципиально улучшает итоговый результат, так как оно сглаживает мелкий шум, 
# на который Собель иначе бы ложно среагировал, оставляя только главные контуры объекта.


import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

for i in range(1, 4):
    print(f"\nЗагрузка изображения №{i}...")
    
    # 53, 54
    uploaded = files.upload()
    filename = list(uploaded.keys())[0]
    print("Загруженный файл:", filename)
    
    # 55, 56
    image = cv2.imread(filename)
    
    if image is None:
        print("Ошибка чтения изображения")
        continue
    
    # 57
    print("Размер изображения:", image.shape)
    
    # 58, 59
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 61, 62
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    sobel_x_abs = cv2.convertScaleAbs(sobel_x)
    sobel_y_abs = cv2.convertScaleAbs(sobel_y)
    
    # 63
    sobel_combined = cv2.addWeighted(sobel_x_abs, 0.5, sobel_y_abs, 0.5, 0)
    
    # 64
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    sobel_x_blur = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y_blur = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    
    sobel_x_blur_abs = cv2.convertScaleAbs(sobel_x_blur)
    sobel_y_blur_abs = cv2.convertScaleAbs(sobel_y_blur)
    sobel_blur_combined = cv2.addWeighted(sobel_x_blur_abs, 0.5, sobel_y_blur_abs, 0.5, 0)
    
    # 60, 65 
    plt.figure(figsize=(18, 12))
    
    plt.subplot(2, 3, 1)
    plt.imshow(image_rgb)
    plt.title(f"Original {i}")
    plt.axis("off")
    
    plt.subplot(2, 3, 2)
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale")
    plt.axis("off")
    
    plt.subplot(2, 3, 3)
    plt.imshow(sobel_x_abs, cmap="gray")
    plt.title("Sobel X")
    plt.axis("off")
    
    plt.subplot(2, 3, 4)
    plt.imshow(sobel_y_abs, cmap="gray")
    plt.title("Sobel Y")
    plt.axis("off")
    
    plt.subplot(2, 3, 5)
    plt.imshow(sobel_combined, cmap="gray")
    plt.title("Combined Sobel")
    plt.axis("off")
    
    plt.subplot(2, 3, 6)
    plt.imshow(sobel_blur_combined, cmap="gray")
    plt.title("Sobel after GaussianBlur")
    plt.axis("off")
    
    plt.show()