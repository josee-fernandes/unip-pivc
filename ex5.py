import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURAÇÃO E CARREGAMENTO ---
caminho_imagem = "ex5.jpg" # Usando a imagem colorida do exercício anterior
img_bgr = cv2.imread(caminho_imagem)

if img_bgr is None:
    print(f"ERRO: Não foi possível carregar a imagem em '{caminho_imagem}'.")
    exit()

# Extrai apenas a área da imagem (ignora o histograma e títulos)
# Estimativa de corte para focar apenas na primeira imagem colorida (Original)
# Vamos usar a imagem colorida inteira como base para a equalização
# A imagem 'ex4_5.jpg' já é o resultado do plot, usaremos a imagem original colorida se disponível.
# Como estamos focando apenas na comparação, usaremos a própria img_bgr (mesmo que seja um plot).

# Para garantir que estamos trabalhando em uma imagem 'pura' BGR, 
# se a imagem carregada for o plot (ex4_5.jpg), esta comparação pode ser distorcida.
# Recomenda-se usar a imagem colorida original que gerou a 'ex4_5.jpg'.
# Assumindo que a imagem original do experimento existe e é válida:
# img_colorida_original = cv2.imread("sua_imagem_colorida_original.jpg")
# Se a imagem carregada já for o resultado do Matplotlib, 
# a análise de cores será baseada nesse plot.

# Para simplificação e foco no ponto do exercício:
# Vamos considerar 'img_bgr' como a imagem colorida que usaremos.

# --- 1. EQUALIZAÇÃO CORRETA: ESPAÇO HSV (Apenas Canal V) ---

# Converte BGR para HSV
img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

# Divide os canais (H - Tonalidade, S - Saturação, V - Brilho/Valor)
h, s, v = cv2.split(img_hsv)

# Equaliza o HISTOGRAMA APENAS NO CANAL V (Brilho/Intensidade)
v_equalizado = cv2.equalizeHist(v)

# Junta os canais novamente
img_hsv_equalizado = cv2.merge([h, s, v_equalizado])

# Converte de volta para BGR para visualização
img_hsv_bgr_result = cv2.cvtColor(img_hsv_equalizado, cv2.COLOR_HSV2BGR)

# --- 2. EQUALIZAÇÃO INCORRETA: ESPAÇO BGR (Direta em todos os canais) ---

# Divide os canais B, G, R
b, g, r = cv2.split(img_bgr)

# Equaliza CADA CANAL DE COR INDIVIDUALMENTE (ERRO COMUM)
b_equalizado = cv2.equalizeHist(b)
g_equalizado = cv2.equalizeHist(g)
r_equalizado = cv2.equalizeHist(r)

# Junta os canais novamente
img_bgr_equalizado = cv2.merge([b_equalizado, g_equalizado, r_equalizado])


# --- 3. PLOTAGEM E COMPARAÇÃO ---

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
plt.subplots_adjust(hspace=0.2, wspace=0.1)

titulos = [
    "Original (BGR)",
    "Equalização CORRETA (Canal V do HSV)",
    "Equalização INCORRETA (Canais BGR Individuais)"
]
imagens = [img_bgr, img_hsv_bgr_result, img_bgr_equalizado]

for i, (img, titulo) in enumerate(zip(imagens, titulos)):
    # Imagem
    ax_img = axes[0, i]
    # Converte BGR para RGB para visualização correta no Matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax_img.imshow(img_rgb)
    ax_img.set_title(titulo, fontsize=12)
    ax_img.axis('off')

    # Histograma (Plotando os 3 canais de cor)
    ax_hist = axes[1, i]
    cores = ('b', 'g', 'r')
    
    # Para a imagem original e o resultado BGR direto, usa-se os canais BGR
    img_hist_base = img
    
    # Se for o resultado HSV, visualmente é BGR, mas a equalização foi no V.
    if "CORRETA" in titulo:
        # Mostra o histograma do canal V (intensidade) para entender a equalização
        ax_hist.set_title("Histograma Canal V", fontsize=8)
        img_temp_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v_plot = cv2.split(img_temp_hsv)[2]
        hist_v = cv2.calcHist([v_plot], [0], None, [256], [0, 256])
        ax_hist.plot(hist_v, color='gray')
    else:
        # Histograma BGR (3 canais)
        ax_hist.set_title("Histograma BGR", fontsize=8)
        for j, cor in enumerate(cores):
            hist = cv2.calcHist([img_hist_base], [j], None, [256], [0, 256])
            ax_hist.plot(hist, color=cor)

    ax_hist.set_xlim([0, 256])
    ax_hist.tick_params(axis='both', which='major', labelsize=7)

plt.suptitle("Comparação de Equalização em Espaços de Cor", fontsize=16, fontweight='bold')
plt.show()