import cv2
import numpy as np

REFERENCE_IMAGE = 'reference.jpg'

imagem_gray = cv2.imread(REFERENCE_IMAGE, cv2.IMREAD_GRAYSCALE)

ruido_gaussiano = np.random.normal(0, 25, imagem_gray.shape).astype(np.uint8) 

imagem_com_ruido = cv2.add(imagem_gray, ruido_gaussiano) 

cv2.imshow('Imagem com ruído', imagem_com_ruido)
cv2.waitKey(0)
cv2.destroyAllWindows()

# import cv2
# import numpy as np
# from matplotlib import pyplot as plt

# # Leitura da imagem em grayscale
# imagem_gray = cv2.imread(REFERENCE_IMAGE, cv2.IMREAD_GRAYSCALE)

# # Criando ruído gaussiano
# ruido_gaussiano = np.random.normal(0, 25, imagem_gray.shape).astype(np.uint8)
# imagem_com_ruido = cv2.add(imagem_gray, ruido_gaussiano)

# # Kernel de nitidez
# kernel_nitidez = np.array([[-1, -1, -1],
#                            [-1,  9, -1],
#                            [-1, -1, -1]])

# # Aplicação do filtro
# imagem_detalhada = cv2.filter2D(imagem_gray, -1, kernel_nitidez)

# # Exibição
# plt.subplot(1,3,1), plt.imshow(imagem_gray, cmap='gray'), plt.title("Original")
# plt.subplot(1,3,2), plt.imshow(imagem_com_ruido, cmap='gray'), plt.title("Com Ruído")
# plt.subplot(1,3,3), plt.imshow(imagem_detalhada, cmap='gray'), plt.title("Com Nitidez")
# plt.show()
