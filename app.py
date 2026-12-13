import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tempfile

class AirfoilImage:
    """Classe 1: Processamento de imagem e detecção da linha de corda."""
    def __init__(self, nome_do_arquivo):
        self.nome = nome_do_arquivo
        self.img_original = cv2.imread(nome_do_arquivo)
        self.contorno = None
        self.bordo_ataque = None
        self.bordo_fuga = None
        self.corda_pixels = 0

    def processar_contorno(self):
        cinza = cv2.cvtColor(self.img_original, cv2.COLOR_BGR2GRAY)
        # Inverte cores: perfil escuro vira branco (255) para o OpenCV detectar
        _, limiar = cv2.threshold(cinza, 127, 255, cv2.THRESH_BINARY_INV)
        contornos, _ = cv2.findContours(limiar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        # Pega o maior contorno encontrado (o aerofólio)
        self.contorno = max(contornos, key=cv2.contourArea)
        pontos = self.contorno.reshape(-1, 2)

        # Bordo de ataque (menor X) e Bordo de fuga (maior X)
        idx_ataque = np.argmin(pontos[:, 0])
        idx_fuga = np.argmax(pontos[:, 0])

        self.bordo_ataque = tuple(pontos[idx_ataque])
        self.bordo_fuga = tuple(pontos[idx_fuga])
        self.corda_pixels = np.linalg.norm(np.array(self.bordo_fuga) - np.array(self.bordo_ataque))

    def gerar_imagem_anotada(self):
        img_anotada = self.img_original.copy()
        # Desenha contorno em verde e linha de corda em vermelho
        cv2.drawContours(img_anotada, [self.contorno], -1, (0, 200, 0), 2)
        cv2.line(img_anotada, self.bordo_ataque, self.bordo_fuga, (0, 0, 255), 2)
        return cv2.cvtColor(img_anotada, cv2.COLOR_BGR2RGB)


class ProfileGeometry:
    """Classe 2: Extracao de métricas geométricas puras"""
    def __init__(self, contorno, corda_pixels):
        self.contorno = contorno.reshape(-1, 2)
        self.corda = corda_pixels
        self.espessura_max = 0
        self.razao_tc = 0

    def calcular_geometria(self):
        # Mede a maior distância vertical (Y) ao longo do perfil
        y_min = np.min(self.contorno[:, 1])
        y_max = np.max(self.contorno[:, 1])
        self.espessura_max = y_max - y_min
        self.razao_tc = self.espessura_max / self.corda
        return self.razao_tc


class AeroCalculator:
    """Classe 3: Cálculo dos coeficientes aerodinâmicos em regime subsônico."""
    def __init__(self, razao_tc, aplicacao="Aeronave"):
        self.tc = razao_tc
        self.aplicacao = aplicacao
        # Faixa ampla de -15° a +25°
        self.angulos_ataque = np.linspace(-15, 25, 200)
        self.c_vertical = None  # CL ou C_Downforce
        self.cd = None

    def simular_curvas(self):
        #Converte os ângulos de graus para radianos
        alpha_rad = np.radians(self.angulos_ataque)

        #Limpa espaços e deixa em minúsculo para evitar erro de digitação no input()
        modo = self.aplicacao.strip().lower()

        #Define física específica para cada aplicação
        if modo == "foguete":
            alpha_0 = 0.0                # Perfil simétrico (em 0° gera zero força)
            k_induzido = 0.045           # Arrasto induzido padrão de aleta
        elif modo == "motorsport":
            alpha_0 = np.radians(-4.0)   # Perfil muito arqueado (alta carga desde 0°)
            k_induzido = 0.085           # Arrasto induzido quase o dobro (asa curta de carro)
        else:  # Aeronave
            alpha_0 = np.radians(-2.0)   # Perfil arqueado moderado de avião
            k_induzido = 0.035           # Asa longa e muito eficiente (baixo arrasto)

        #Teoria do perfil fino (parte reta da curva)
        cl_linear = 2 * np.pi * (alpha_rad - alpha_0)

        #Ponto de estol dinâmico: perfis mais grossos estolam mais tarde (entre 10° e 17°)
        angulo_estol = np.clip(10 + (40 * self.tc), 10, 17)
        estol_pos = np.where(self.angulos_ataque > angulo_estol, 0.045 * (self.angulos_ataque - angulo_estol)**2, 0)
        estol_neg = np.where(self.angulos_ataque < -angulo_estol, 0.045 * (self.angulos_ataque + angulo_estol)**2, 0)

        #Salva sustentação/downforce e calcula o arrasto contínuo (Hoerner)
        self.c_vertical = cl_linear - estol_pos + estol_neg
        cd0 = 0.006 * (1 + 2 * self.tc)
        self.cd = cd0 + k_induzido * (cl_linear ** 2)




class AeroDashboard:
    """Classe 4: Tabelas (Pandas) e visualização gráfica (Matplotlib)."""
    def __init__(self, coeficientes, imagem_obj, razao_tc):
        self.coeficientes = coeficientes
        self.img_obj = imagem_obj
        self.tc = razao_tc
        self.nome_coef = "Coef. Downforce (C_Downforce)" if coeficientes.aplicacao == "Motorsport" else "Coef. Sustentação (CL)"

    def gerar_tabela(self):
        eficiencia = self.coeficientes.c_vertical / self.coeficientes.cd
        df = pd.DataFrame({
            "Ângulo (°)": np.round(self.coeficientes.angulos_ataque, 1),
            self.nome_coef: np.round(self.coeficientes.c_vertical, 3),
            "Coef. Arrasto (CD)": np.round(self.coeficientes.cd, 4),
            "Eficiência": np.round(eficiencia, 1)
        })
        return df

    def plotar_resultados(self):
        fig, axs = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"AeroProfile Lab — Modo: {self.coeficientes.aplicacao} | Espessura (t/c): {self.tc:.1%}", fontsize=13, fontweight="bold")

        # 1. Imagem processada com linha de corda
        axs[0, 0].imshow(self.img_obj.gerar_imagem_anotada())
        axs[0, 0].set_title("Geometria Detectada (Linha Vermelha = Corda)")
        axs[0, 0].axis("off")

        # 2. Gráfico 1: Ângulo vs CL / C_Downforce
        axs[0, 1].plot(self.coeficientes.angulos_ataque, self.coeficientes.c_vertical, color="royalblue", lw=2)
        axs[0, 1].set_title(f"Ângulo de Ataque vs {self.nome_coef}")
        axs[0, 1].set_xlabel("Ângulo de Ataque α (°)")
        axs[0, 1].set_ylabel(self.nome_coef)
        axs[0, 1].grid(True, linestyle="--", alpha=0.6)

        # 3. Gráfico 2: Ângulo vs CD
        axs[1, 0].plot(self.coeficientes.angulos_ataque, self.coeficientes.cd, color="crimson", lw=2)
        axs[1, 0].set_title("Ângulo de Ataque vs Coeficiente de Arrasto (CD)")
        axs[1, 0].set_xlabel("Ângulo de Ataque α (°)")
        axs[1, 0].set_ylabel("Coeficiente de Arrasto (CD)")
        axs[1, 0].grid(True, linestyle="--", alpha=0.6)

        # 4. Gráfico 3: Polar de Arrasto
        axs[1, 1].plot(self.coeficientes.cd, self.coeficientes.c_vertical, color="darkgreen", lw=2)
        axs[1, 1].set_title(f"Polar de Arrasto ({self.nome_coef} x CD)")
        axs[1, 1].set_xlabel("Coeficiente de Arrasto (CD)")
        axs[1, 1].set_ylabel(self.nome_coef)
        axs[1, 1].grid(True, linestyle="--", alpha=0.6)

        plt.tight_layout()
        return fig
# --- INTERFACE WEB DO STREAMLIT ---
st.set_page_config(page_title="AeroProfile Lab", layout="wide")

st.title("🛩️ AeroProfile Lab — Análise Aerodinâmica via Visão Computacional")
st.markdown("Faça o upload da imagem de um perfil aerodinâmico para extrair sua geometria e simular suas curvas características.")
with st.expander("📚 Base Teórica, Equações e Referências Utilizadas", expanded=True):
    st.markdown("""
    Os cálculos do **AeroProfile Lab** fundamentam-se na aerodinâmica clássica subsônica e em correlações empíricas de engenharia:

    * **1. Geometria do Perfil (NACA / Abbott & Von Doenhoff):** Extração da razão espessura-corda ($t/c$) a partir da segmentação de contorno via visão computacional:
      $$\\frac{t}{c} = \\frac{y_{\\max} - y_{\\min}}{x_{\\text{BF}} - x_{\\text{BA}}}$$

    * **2. Coeficiente de Sustentação ($C_L$) — Teoria do Aerofólio Fino (Anderson):** No regime linear (antes do estol), a sustentação cresce proporcionalmente ao ângulo de ataque efetivo ($\alpha - \alpha_0$) com inclinação teórica de $2\pi\\text{ rad}^{-1}$ ($\approx 0{,}11\\text{ grau}^{-1}$), seguida de queda parabólica após o ângulo crítico de estol ($\alpha_{\\text{stall}}$):
      $$C_L(\\alpha) = 2\\pi \\left(\\alpha - \\alpha_0\\right) \\quad \\text{(regime linear)}$$

    * **3. Coeficiente de Arrasto ($C_D$) — Polar de Arrasto Clássica & Correlação de Hoerner:** O arrasto total combina o arrasto parasita mínimo ($C_{D0}$, estimado em função da espessura relativa $t/c$ segundo Hoerner) com o arrasto induzido pela sustentação:
      $$C_D = C_{D0}\\left(\\frac{t}{c}\\right) + k \\cdot C_L^2$$

    * **4. Eficiência Aerodinâmica ($E$):** Razão entre sustentação gerada e arrasto produzido (maximizada no ponto de tangência da reta partindo da origem na Polar de Arrasto):
      $$E = \\frac{C_L}{C_D}$$

    **Referências Bibliográficas:**
    * ANDERSON, J. D. *Fundamentals of Aerodynamics*. McGraw-Hill.
    * ABBOTT, I. H.; VON DOENHOFF, A. E. *Theory of Wing Sections*. Dover Publications.
    * HOERNER, S. F. *Fluid-Dynamic Drag*. Hoerner Fluid Dynamics.
    """)
# Barra lateral com os controles interativos
st.sidebar.header("Parâmetros da Simulação")
arquivo_upado = st.sidebar.file_uploader("Envie a imagem do aerofólio (PNG/JPG)", type=["png", "jpg", "jpeg"])
aplicacao = st.sidebar.selectbox("Selecione a Aplicação", ["Aeronave", "Foguete", "Motorsport"])

if arquivo_upado is not None:
    # Salva a imagem enviada em um arquivo temporário para o OpenCV ler pelo caminho
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
        tmp_file.write(arquivo_upado.read())
        caminho_imagem = tmp_file.name

    # Executa exatamente o seu pipeline POO
    perfil_img = AirfoilImage(caminho_imagem)
    perfil_img.processar_contorno()

    geometria = ProfileGeometry(perfil_img.contorno, perfil_img.corda_pixels)
    tc_medido = geometria.calcular_geometria()

    fisica = AeroCalculator(razao_tc=tc_medido, aplicacao=aplicacao)
    fisica.simular_curvas()

    painel = AeroDashboard(fisica, perfil_img, tc_medido)

    # Métricas em destaque no topo da tela
    col1, col2, col3 = st.columns(3)
    col1.metric("Modo de Operação", aplicacao)
    col2.metric("Espessura Relativa (t/c)", f"{tc_medido * 100:.1f}%")
    col3.metric("Eficiência Máxima (CL/CD)", f"{max(fisica.c_vertical / fisica.cd):.1f}")

    # Exibe os gráficos na página web
    st.subheader("Painel Aerodinâmico")
    fig = painel.plotar_resultados()
    st.pyplot(fig)

    # Exibe a tabela de dados
    st.subheader("Tabela de Dados Aerodinâmicos")
    tabela_resultados = painel.gerar_tabela()
    st.dataframe(tabela_resultados.iloc[::10], use_container_width=True)
else:
    st.info("👈 Envie uma imagem de perfil aerodinâmico na barra lateral para iniciar a simulação.")
