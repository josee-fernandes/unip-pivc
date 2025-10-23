import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- 0. CONFIGURAÇÃO INICIAL E CARREGAMENTO DA IMAGEM ---
# Coloque sua imagem colorida no mesmo diretório ou use o caminho completo.
caminho_imagem = "ex3.jpg" 
img_colorida = cv2.imread(caminho_imagem)

if img_colorida is None:
    print(f"ERRO: Não foi possível carregar a imagem em '{caminho_imagem}'. Verifique o caminho/nome do arquivo.")
    exit()

# Função auxiliar para calcular o histograma (usa o canal de Luminosidade se for colorida)
def calcular_e_plotar_histograma(img, titulo, ax):
    """Calcula e plota o histograma, tratando imagens Coloridas (BGR) e Grayscale."""
    
    # 1. Trata a imagem de entrada:
    if len(img.shape) == 3: # Imagem colorida (BGR)
        # Calcula histograma para cada canal (BGR)
        cores = ('b', 'g', 'r')
        for i, cor in enumerate(cores):
            hist = cv2.calcHist([img], [i], None, [256], [0, 256])
            ax.plot(hist, color=cor)
        ax.set_title(titulo + " (Cores BGR)", fontsize=12)
    else: # Imagem Grayscale (1 canal)
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        ax.plot(hist, color='black')
        ax.set_title(titulo + " (Escala de Cinza)", fontsize=12)
    
    ax.set_xlim([0, 256])
    ax.tick_params(axis='both', which='major', labelsize=12)


# ----------------------------------------------------
#               A) IMAGEM EM GRAYSCALE
# ----------------------------------------------------
# Converte o espaço de cores BGR para Grayscale.
img_grayscale = cv2.cvtColor(img_colorida, cv2.COLOR_BGR2GRAY)


# ----------------------------------------------------
#               B) IMAGEM MAIS ESCURA
# ----------------------------------------------------
# Escurecer: Subtrair um valor constante de todos os pixels (Beta negativo).
# Usamos cv2.convertScaleAbs para aplicar a operação de forma segura.
# Fórmula: g(x) = f(x) + beta (sendo beta o parâmetro de brilho)
BETA_ESCURO = -50 
img_escura = cv2.convertScaleAbs(img_colorida, alpha=1.0, beta=BETA_ESCURO)


# ----------------------------------------------------
#               C) IMAGEM MAIS CLARA
# ----------------------------------------------------
# Clarear: Adicionar um valor constante a todos os pixels (Beta positivo).
BETA_CLARO = 80
img_clara = cv2.convertScaleAbs(img_colorida, alpha=1.0, beta=BETA_CLARO)


# ----------------------------------------------------
#               D) IMAGEM COM DETALHES MAIS FINOS (NITIDEZ)
# ----------------------------------------------------
# Usa a técnica de "Unsharp Masking" (Máscara de Desfoque) ou um kernel de nitidez forte.
# Usaremos um kernel de convolução (filtro passa-alta) para nitidez.
kernel_nitidez = np.array([
    [-1, -1, -1],
    [-1,  9, -1],
    [-1, -1, -1]
], dtype=np.float32)

# Aplica a convolução. Usamos -1 para manter a profundidade de bits (uint8)
img_detalhada = cv2.filter2D(img_colorida, -1, kernel_nitidez)

# --- 1. CONFIGURAÇÃO DA VISUALIZAÇÃO (Matplotlib) ---
# Cria uma figura com 4 linhas e 2 colunas: 4 transformações * (Imagem + Histograma)
fig, axes = plt.subplots(4, 2, figsize=(12, 16))
plt.subplots_adjust(hspace=0.35, wspace=0.1)

dados_plot = [
    (img_grayscale, 'a) Grayscale', 0),
    (img_escura, f'b) Mais Escura (β={BETA_ESCURO})', 1),
    (img_clara, f'c) Mais Clara (β={BETA_CLARO})', 2),
    (img_detalhada, 'd) Detalhes Mais Finos (Nitidez)', 3)
]

# --- 2. GERAÇÃO E PLOTAGEM ---
for img, titulo, i in dados_plot:
    # Coluna 0: Imagem
    ax_img = axes[i, 0]
    # aumentar o tamanho da imagem
    ax_img.set_aspect('equal')
    
    # OpenCV usa BGR. Matplotlib espera RGB. Converte apenas para visualização.
    if len(img.shape) == 3:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax_img.imshow(img_rgb)
    else:
        ax_img.imshow(img, cmap='gray')
    
    ax_img.set_title(titulo, fontsize=12, fontweight='bold')
    ax_img.axis('off')

    # Coluna 1: Histograma
    ax_hist = axes[i, 1]
    calcular_e_plotar_histograma(img, f"Histograma de {titulo}", ax_hist)

plt.suptitle("Análise de Transformações de Imagem e seus Histograma", fontsize=10, fontweight='bold')
plt.show()