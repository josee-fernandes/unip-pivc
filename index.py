import cv2
import numpy as np
from matplotlib import pyplot as plt

original_image = cv2.imread("4k.jpg")

# Leitura da imagem em grayscale
# gray_image = cv2.imread("4k.jpg", cv2.IMREAD_GRAYSCALE)

# Criando ruído gaussiano
gaussian_noise = np.random.normal(0, 25, original_image.shape).astype(np.uint8)
noisy_image = cv2.add(original_image, gaussian_noise)

# Kernel de nitidez
# kernel_nitidez = np.array([[-1, -1, -1],
#                            [-1,  9, -1],
#                            [-1, -1, -1]])

# Aplicação do filtro
# imagem_detalhada = cv2.filter2D(imagem_gray, -1, kernel_nitidez)

# Exibição
cv2.imshow('Imagem original', original_image)
cv2.imshow('Imagem com ruído', noisy_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
