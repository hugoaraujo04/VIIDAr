"""
Testes estatísticos: Friedman + pós-teste de Nemenyi.

As 684 imagens são avaliadas por todos os métodos, então as amostras são
pareadas: cada imagem é um bloco do teste de Friedman.

Como usar (de qualquer pasta):
    python friedman_nemenyi.py

Entradas: ../<metrica>/resultados_especificos/<metodo>.json
Saídas (nesta pasta):
    nemenyi_<metrica>.csv    p-valores do Nemenyi (matriz simétrica)
    nemenyi_<metrica>.png    mapa de significância de cada par de métodos
    friedman.csv             estatística do Friedman, p-valor, W de Kendall e diferença crítica do Nemenyi
    postos_medios.csv        posto médio de cada método por métrica (posto 1 = maior nota)
    medianas.csv             n, mediana, Q1, Q3 e média de cada método por métrica

Detalhes:
- Friedman: scipy.stats.friedmanchisquare, que já aplica a correção para empates.
- Nemenyi: scikit_posthocs.posthoc_nemenyi_friedman. Os postos são calculados dentro
  de cada imagem, e métodos empatados recebem o posto médio.
- Dependências: numpy, pandas, scipy, scikit-posthocs, matplotlib, seaborn.
"""

import json
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import stats

PASTA_SAIDA = Path(__file__).resolve().parent
PASTA_METRICAS = PASTA_SAIDA.parent

ALFA = 0.05

# (arquivo JSON, nome usado nos CSVs, nome exibido nos gráficos)
METODOS = [
    ("viida", "VIIDA", "VIIDA"),
    ("cov_sem_pos", "CoV sem pós", "VIIDAr-CoV"),
    ("cov_com_pos", "CoV com pós", "VIIDAr-CoV-P"),
    ("cot", "CoT", "VIIDAr-CoT"),
    ("few_shot", "Few-Shot", "VIIDAr-FS"),
    ("qwen_isolado", "Qwen isolado", "Qwen-DV"),
    ("qwen_generico", "Qwen genérico", "Qwen-G"),
]

# (sufixo dos arquivos de saída, título, pasta da métrica, como extrair a nota de uma entrada)
METRICAS = [
    ("cider", "CIDEr", "cider", lambda e: e["cider"]),
    ("spice", "SPICE", "spice", lambda e: e["spice"]),
    ("fleur", "FLEUR", "fleur", lambda e: e["fleur"]),
    ("reffleur", "RefFLEUR", "fleur", lambda e: e["reffleur"]),
    ("vqascore", "VQAScore", "vqascore", lambda e: e["vqascore"]),
    ("invide", "InViDe", "invide", lambda e: e["invide"]),
    ("spice_objetos", "SPICE - Objetos", "spice", lambda e: e["categorias"]["Object"]["f"]),
    ("spice_atributos", "SPICE - Atributos", "spice", lambda e: e["categorias"]["Attribute"]["f"]),
    ("spice_relacoes", "SPICE - Relações", "spice", lambda e: e["categorias"]["Relation"]["f"]),
    ("spice_cores", "SPICE - Cores", "spice", lambda e: e["categorias"]["Color"]["f"]),
    ("invide_cl", "InViDe - CL", "invide", lambda e: e["syntax_tags_norm"]),
    ("invide_ce", "InViDe - CE", "invide", lambda e: e["coverage"]),
    ("invide_dp", "InViDe - DP", "invide", lambda e: e["descr_subj_norm"]),
    ("invide_de", "InViDe - DE", "invide", lambda e: e["descr_scen_norm"]),
    ("invide_ct", "InViDe - CT", "invide", lambda e: e["penalty"]),
]

# Classes de significância e cores dos gráficos
ROTULOS = ["NS", "p < 0.05", "p < 0.01", "p < 0.001"]
CORES = ["#d7191c", "#b2abd2", "#abd9e9", "#2c7bb6"]


def classe(p):
    """0 = NS, 1 = p < 0.05, 2 = p < 0.01, 3 = p < 0.001."""
    if p < 0.001:
        return 3
    if p < 0.01:
        return 2
    if p < ALFA:
        return 1
    return 0


@lru_cache(maxsize=None)
def carregar(pasta, arquivo):
    """Lê os resultados por imagem e devolve {id da imagem: entrada}."""
    caminho = PASTA_METRICAS / pasta / "resultados_especificos" / f"{arquivo}.json"
    with open(caminho, encoding="utf-8") as f:
        dados = json.load(f)
    if isinstance(dados, list):  # InViDe: lista de entradas com "image_id"
        return {e["image_id"]: e for e in dados}
    return {k.removesuffix(".jpg"): v for k, v in dados.items()}  # demais: chave "<id>.jpg"


def tabela_metrica(pasta, extrair):
    """Monta a tabela imagens x métodos, alinhada pelo id da imagem (dados pareados)."""
    ids = sorted(carregar(pasta, METODOS[0][0]))
    colunas = {}
    for arquivo, nome, _ in METODOS:
        dados = carregar(pasta, arquivo)
        if set(dados) != set(ids):
            raise ValueError(f"{pasta}/{arquivo}: as imagens não coincidem com as de {METODOS[0][0]}")
        valores = [extrair(dados[i]) for i in ids]
        if any(v is None or v == "" for v in valores):
            raise ValueError(f"{pasta}/{arquivo}: há notas ausentes; o Friedman exige blocos completos")
        colunas[nome] = [float(v) for v in valores]
    return pd.DataFrame(colunas, index=ids)


def friedman(tabela):
    n, k = tabela.shape
    qui2, p = stats.friedmanchisquare(*(tabela[c].to_numpy() for c in tabela.columns))
    w_kendall = qui2 / (n * (k - 1))
    # Diferença crítica do Nemenyi (Demšar, 2006): q_alfa * sqrt(k(k+1) / 6N)
    q_alfa = stats.studentized_range.ppf(1 - ALFA, k, np.inf) / np.sqrt(2)
    dc = q_alfa * np.sqrt(k * (k + 1) / (6 * n))
    return {"n": n, "k": k, "qui_quadrado": qui2, "gl": k - 1, "p_valor": p,
            "w_kendall": w_kendall, f"dc_nemenyi_alfa_{ALFA}": dc}


def nemenyi(tabela):
    p = sp.posthoc_nemenyi_friedman(tabela.to_numpy())
    p.index = p.columns = tabela.columns
    return p.clip(0, 1)


def grafico(p_valores, titulo, caminho):
    nomes = [exibido for _, _, exibido in METODOS]
    classes = np.vectorize(classe)(p_valores.to_numpy())
    mascara = np.triu(np.ones_like(classes, dtype=bool))  # só o triângulo inferior, sem a diagonal

    fig, ax = plt.subplots(figsize=(7, 5.6))
    sns.heatmap(classes, mask=mascara, cmap=ListedColormap(CORES), vmin=-0.5, vmax=3.5,
                cbar=False, linewidths=1, linecolor="white", square=True,
                xticklabels=nomes, yticklabels=nomes, ax=ax)
    ax.tick_params(axis="x", labelrotation=90)
    ax.tick_params(axis="y", labelrotation=0)
    ax.set_title(titulo, fontweight="bold", fontsize=14)
    legenda = [Patch(facecolor=c, label=r) for c, r in zip(CORES, ROTULOS)]
    ax.legend(handles=legenda, loc="center left", bbox_to_anchor=(1.05, 0.5), frameon=False)
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def resumo_descritivo(tabela, titulo):
    linhas = []
    for nome in tabela.columns:
        v = tabela[nome]
        linhas.append({"metrica": titulo, "sistema": nome, "n": v.size, "mediana": v.median(),
                       "q1": v.quantile(0.25), "q3": v.quantile(0.75), "media": v.mean()})
    return linhas


def main():
    resultados_friedman, postos, medianas = [], {}, []

    for sufixo, titulo, pasta, extrair in METRICAS:
        tabela = tabela_metrica(pasta, extrair)

        resultados_friedman.append({"metrica": titulo, **friedman(tabela)})
        postos[titulo] = tabela.rank(axis=1, ascending=False).mean()  # posto 1 = maior nota
        medianas += resumo_descritivo(tabela, titulo)

        p = nemenyi(tabela)
        p.to_csv(PASTA_SAIDA / f"nemenyi_{sufixo}.csv")
        grafico(p, titulo, PASTA_SAIDA / f"nemenyi_{sufixo}.png")

    pd.DataFrame(resultados_friedman).to_csv(PASTA_SAIDA / "friedman.csv", index=False)
    pd.DataFrame(postos).T.rename_axis("metrica").to_csv(PASTA_SAIDA / "postos_medios.csv")
    pd.DataFrame(medianas).to_csv(PASTA_SAIDA / "medianas.csv", index=False)

    print(pd.DataFrame(resultados_friedman).to_string(index=False))


if __name__ == "__main__":
    main()
