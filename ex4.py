import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- 1. FUNÇÕES DE PROCESSAMENTO ---

def create_image_variants(img_path="ex4.jpg"):
    """
    Carrega uma imagem e cria suas variantes: Original (Grayscale e Color), Escura, Clara, e com Ruído.
    """
    try:
        # Tenta carregar a imagem. Se falhar, cria uma imagem de teste.
        img_color = cv2.imread(img_path)
        if img_color is None:
            raise FileNotFoundError(f"Não foi possível carregar a imagem em: {img_path}")
    except FileNotFoundError:
        print("AVISO: Imagem de teste não encontrada. Criando imagem de gradiente sintética.")
        # Cria uma imagem sintética (gradiente) para teste, em caso de falha no carregamento
        size = 256
        gradiente = np.arange(size, dtype=np.uint8)
        img_color_base = np.tile(gradiente, (size, 1))
        img_color = cv2.cvtColor(img_color_base, cv2.COLOR_GRAY2BGR)

    # 1. Grayscale (Canal de intensidade para HE/CLAHE)
    img_grayscale = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    
    # 2. Imagem Escura (reduzindo a intensidade)
    # Subtrai um valor, limitando a zero
    img_dark = cv2.addWeighted(img_grayscale, 0.5, img_grayscale, 0, -50)
    
    # 3. Imagem Clara (aumentando a intensidade)
    # Adiciona um valor, limitando a 255
    img_light = cv2.addWeighted(img_grayscale, 1.0, np.zeros_like(img_grayscale, dtype=np.uint8), 0, 80)
    
    # 4. Imagem com Ruído (Adiciona Ruído Gaussiano)
    ruido = np.zeros(img_grayscale.shape, dtype=np.int16)
    cv2.randn(ruido, 0, 25) # Média 0, Desvio Padrão 25
    img_noise = cv2.add(img_grayscale, ruido, dtype=cv2.CV_8U)
    
    # A 'original' colorida é tratada de forma especial (Equalização no canal V do HSV)
    # A 'original' grayscale é a base para as demais
    return {
        "Original (Grayscale)": img_grayscale,
        "Original (Color)": img_color,
        "Escura": img_dark,
        "Clara": img_light,
        "Com Ruído": img_noise
    }

def apply_equalizations(img_gray, clipLimit1, tileGridSize1, clipLimit2, tileGridSize2):
    """Aplica HE e CLAHE com 2 conjuntos de parâmetros."""
    
    # 1. Equalização Básica de Histograma (HE)
    img_he = cv2.equalizeHist(img_gray)
    
    # 2. CLAHE com Parâmetro 1 (clipLimit baixo, tile pequeno)
    clahe1 = cv2.createCLAHE(clipLimit=clipLimit1, tileGridSize=tileGridSize1)
    img_clahe1 = clahe1.apply(img_gray)
    
    # 3. CLAHE com Parâmetro 2 (clipLimit alto, tile grande)
    clahe2 = cv2.createCLAHE(clipLimit=clipLimit2, tileGridSize=tileGridSize2)
    img_clahe2 = clahe2.apply(img_gray)
    
    return img_he, img_clahe1, img_clahe2

def process_and_plot(img_name, img_input, clipL1, tileS1, clipL2, tileS2):
    """Aplica as equalizações e plota os resultados e histogramas."""
    
    is_color = len(img_input.shape) == 3
    
    if is_color:
        # Para imagens coloridas, aplicamos HE/CLAHE no canal de intensidade (V do HSV)
        img_hsv = cv2.cvtColor(img_input, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(img_hsv)
        
        v_he, v_clahe1, v_clahe2 = apply_equalizations(v, clipL1, tileS1, clipL2, tileS2)
        
        # Reconstrói a imagem colorida
        img_he = cv2.cvtColor(cv2.merge([h, s, v_he]), cv2.COLOR_HSV2BGR)
        img_clahe1 = cv2.cvtColor(cv2.merge([h, s, v_clahe1]), cv2.COLOR_HSV2BGR)
        img_clahe2 = cv2.cvtColor(cv2.merge([h, s, v_clahe2]), cv2.COLOR_HSV2BGR)
        
        # Para o histograma, usamos o canal V
        hist_input_data = v
    else:
        # Para imagens em Grayscale, aplicamos diretamente
        img_he, img_clahe1, img_clahe2 = apply_equalizations(img_input, clipL1, tileS1, clipL2, tileS2)
        hist_input_data = img_input

    # Cria a figura e os subplots
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(f"Comparação de Equalização para a Imagem: {img_name}", fontsize=16)

    results = [
        (img_input, f"{img_name}\n(Original/Variante)"),
        (img_he, "HE (Equalização Básica)"),
        (img_clahe1, f"CLAHE 1\n(Clip={clipL1}, Tile={tileS1})"),
        (img_clahe2, f"CLAHE 2\n(Clip={clipL2}, Tile={tileS2})")
    ]

    images_to_plot = [img_input, img_he, img_clahe1, img_clahe2]

    for i, (img, title) in enumerate(results):
        # Plota a imagem
        ax_img = axes[0, i]
        if is_color:
             # O OpenCV lê BGR, Matplotlib espera RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax_img.imshow(img_rgb)
        else:
            ax_img.imshow(img, cmap='gray')
        ax_img.set_title(title, fontsize=10)
        ax_img.axis('off')

        # Plota o Histograma
        ax_hist = axes[1, i]
        
        # Histograma do canal V para imagens coloridas (HE/CLAHE só altera o V)
        if is_color:
             hist_data = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [2], None, [256], [0, 256])
        elif i == 0:
            # Histograma da imagem de entrada (grayscale)
            hist_data = cv2.calcHist([img_input], [0], None, [256], [0, 256])
        else:
            # Histograma das imagens equalizadas (grayscale)
            hist_data = cv2.calcHist([img], [0], None, [256], [0, 256])
            
        ax_hist.plot(hist_data, color='gray')
        ax_hist.set_xlim([0, 256])
        ax_hist.set_ylim(0)
        ax_hist.set_title("Histograma", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

# --- 2. EXECUÇÃO ---

# Parâmetros CLAHE sugeridos
CLIP1 = 2.0
TILE1 = (8, 8)
CLIP2 = 4.0
TILE2 = (16, 16)

# Carrega e prepara as variantes
image_variants = create_image_variants(img_path="ex4.jpg") # <-- TROQUE AQUI PELO NOME DA SUA IMAGEM

# Cenários:
# 1. Original (Grayscale)
process_and_plot("Original (Grayscale)", image_variants["Original (Grayscale)"], CLIP1, TILE1, CLIP2, TILE2)

# 2. Imagem Escura
process_and_plot("Escura", image_variants["Escura"], CLIP1, TILE1, CLIP2, TILE2)

# 3. Imagem Clara
process_and_plot("Clara", image_variants["Clara"], CLIP1, TILE1, CLIP2, TILE2)

# 4. Imagem com Ruído
process_and_plot("Com Ruído", image_variants["Com Ruído"], CLIP1, TILE1, CLIP2, TILE2)

# 5. Original (Colorida) - Tratamento especial no canal V
process_and_plot("Original (Color)", image_variants["Original (Color)"], CLIP1, TILE1, CLIP2, TILE2)