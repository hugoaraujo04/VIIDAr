import re
import sys
import time
from pathlib import Path

# __file__ = caminho deste script
# .resolve(), caminho absoluto
# .parent, pasta do script (cov)
# .parent, pasta acima = RAIZ
RAIZ = Path(__file__).resolve().parent.parent

# Faz o Python enxergar o json_process.py, que está na raiz.
sys.path.insert(0, str(RAIZ))

import json_process

# Pós-processamento determinístico do resultado do estágio 3 do COV.
# Não usa modelo: apenas reinsere no parágrafo final fatos que a VLM verificou no estágio 2
# e que a LLM do estágio 3 deixou de escrever. Nenhuma informação nova é criada.
# Regra 1 (maquiagem): fato "Yes." para maquiagem e parágrafo sem "makeup" -> "She is also wearing makeup." após a frase "is wearing".
# Regra 2 (calvície): fato "Bald." para o cabelo e parágrafo sem "bald" -> "He is bald." após a primeira frase.

# Respostas que não informam valor de cabelo (não contradizem a calvície)
SEM_VALOR_CABELO = ("bald", "absent", "not verifiable")


# Função para montar os pares (pergunta, resposta) de uma imagem, ambos em minúsculas e sem pontuação final
def monta_pares(questoes, respostas):
    lista_questoes_img = questoes.strip().split("\n")
    lista_respostas_img = respostas.strip().split("\n")

    pares = []

    for questao, resposta in zip(lista_questoes_img, lista_respostas_img):
        questao_limpa = questao.strip() 
        resposta_limpa = resposta.strip()

        # Verifica se a resposta possui uma numeração no formato "n. "
        if ". " in resposta_limpa:
            resposta_limpa = resposta_limpa.split(". ", 1)[1]

        # Faz o mesmo para pergunta
        if ". " in questao_limpa:
            questao_limpa = questao_limpa.split(". ", 1)[1]
        
        pares.append( (questao_limpa.lower(), resposta_limpa.lower().strip(" .")) )

    return pares


# Função para separar o parágrafo em frases
def separa_frases(paragrafo):
    frases = re.split(r"(?<=\.)\s+", paragrafo.strip()) # Separa frases por "." ignorando espaços em branco consecutivos
    resultado = []

    for frase in frases:
        frase = frase.strip()
        if frase:
            resultado.append(frase) #armazena cada frase em um vetor

    return resultado

# Função para descobrir o pronome da pessoa a partir da primeira frase (sujeito)
def pronome(frases):
    if re.search(r"\b(woman|girl)\b", frases[0], re.I):
        return "She"

    return "He"

# Regra 1: acrescenta a maquiagem em uma frase própria, logo após a frase "is wearing"
# (não mexe na lista de itens, então não depende de reconhecer roupas, cores ou acessórios)
def corrige_maquiagem(frases, pares):
    maquiagem_confirmada = False
    for questao, resposta in pares:
        if "makeup" in questao and resposta == "yes": # se a resposta para uma pergunta sobre maquiagem foi "yes"
            maquiagem_confirmada = True

    if not maquiagem_confirmada or "makeup" in " ".join(frases).lower():
        return frases, False

    for i, frase in enumerate(frases):
        if " is wearing " in frase: # Se já existe uma frase "she is wearing"
            frases.insert(i + 1, pronome(frases) + " is also wearing makeup.")
            return frases, True

    # Sem frase "is wearing": cria "She is wearing makeup." antes da frase do fundo
    posicao = len(frases)
    if frases[-1].lower().startswith("in the background"): # Se a última frase começa com "in the background"
        posicao = len(frases) - 1
    frases.insert(posicao, pronome(frases) + " is wearing makeup.")

    return frases, True


# Regra 2: acrescenta "He is bald." logo após a primeira frase (sujeito)
def corrige_calvicie(frases, pares):
    fatos_cabelo = []

    for questao, resposta in pares:
        if "hair" in questao and not re.search(r"beard|mustache|facial", questao):
            fatos_cabelo.append(resposta)

    # Só corrige quando algum fato diz "bald" e nenhum outro fato de cabelo informa um valor (cor/comprimento)
    calvicie_confirmada = False
    sem_conflito = True
    for resposta in fatos_cabelo:
        if resposta.startswith("bald"):
            calvicie_confirmada = True
        if not resposta.startswith(SEM_VALOR_CABELO): 
            sem_conflito = False

    if not calvicie_confirmada or not sem_conflito: 
        return frases, False

    # Não corrige se o parágrafo já fala em calvície ou ainda descreve cabelo (evita "He is bald. He has short black hair.")
    paragrafo = " ".join(frases).lower()
    if "bald" in paragrafo or " hair" in paragrafo:
        return frases, False

    frases.insert(1, pronome(frases) + " is bald.")

    return frases, True


def main():
    lista_id_imagem, lista_descricoes = json_process.carrega_resultado_cov()
    _, lista_questoes = json_process.carrega_questoes_imagem()
    _, lista_respostas = json_process.carrega_respostas_imagem()

    resultados = []

    for id_imagem, descricao, questoes, respostas in zip(lista_id_imagem, lista_descricoes, lista_questoes, lista_respostas):
        pares = monta_pares(questoes, respostas)
        frases = separa_frases(descricao)
        correcoes = []

        frases, corrigiu = corrige_maquiagem(frases, pares)
        if corrigiu:
            correcoes.append("makeup")

        frases, corrigiu = corrige_calvicie(frases, pares)
        if corrigiu:
            correcoes.append("bald")

        resultados.append({
            "id_imagem": id_imagem,
            "description": " ".join(frases),
            "description_original": descricao, # Saída do modelo, antes do pós-processamento
            "corrections": correcoes,
        })

    # Exporta as descrições pós-processadas para um arquivo JSON denominado results_cov_pos.json
    json_process.exporta_resultado_cov_pos(resultados)

if __name__ == "__main__":
    main()
