import cv2
import numpy as np

# Aumente drasticamente o desvio padrão (o segundo valor)
DESVIO_PADRAO = 25 # Valor alto para garantir que o ruído seja visível

original_image = cv2.imread("4k.jpg")

# --- Verificação de Imagem ---
if original_image is None:
    print("ERRO: Não foi possível carregar a imagem '4k.jpg'. Verifique o caminho.")
    exit()

# 1. Converte a imagem para float32 para permitir valores temporariamente
# maiores que 255 ou menores que 0.
float_image = original_image.astype(np.float32)

# 2. Cria o Ruído Gaussiano (valores positivos e negativos)
gaussian_noise = np.random.normal(0, DESVIO_PADRAO, original_image.shape)

# 3. Adiciona o Ruído
noisy_float_image = float_image + gaussian_noise

# 4. Limita (Clips) os valores para o intervalo de 0 a 255
# Tudo abaixo de 0 vira 0, tudo acima de 255 vira 255.
clipped_image = np.clip(noisy_float_image, 0, 255)

# 5. Converte o resultado final de volta para uint8
noisy_image = clipped_image.astype(np.uint8)

# Exibição
cv2.imshow('1 - Imagem Original', original_image)
cv2.imshow(f'2 - Imagem com Ruido (sigma={DESVIO_PADRAO})', noisy_image)
cv2.waitKey(0)
cv2.destroyAllWindows()