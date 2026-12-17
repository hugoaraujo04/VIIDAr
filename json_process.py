import json
from pathlib import Path

# Pasta onde este arquivo está (VIIDA-and-InViDe)
RAIZ = Path(__file__).resolve().parent

# Pastas de cada técnica (ajuste os nomes se as suas forem diferentes)
PASTA_COV = RAIZ / "cov"
PASTA_COT = RAIZ / "cot"
PASTA_FEW_SHOT = RAIZ / "few_shot"
PASTA_QWEN_ISOLADO = RAIZ / "qwen_isolado"

# Pasta das imagens
DATASET_DIR = RAIZ / "webinar_dataset"


def exporta_dados_vqa(dados_vqa):
    # primeiro parametro é o diretório com nome do arquivo
    # 'w' é a marcação de escrita no arquivo
    with open(RAIZ / "dados_vqa.json", 'w') as arquivo: 
        json.dump(dados_vqa, arquivo)


def exporta_respostas_imagem(image_answers):
    with open(PASTA_COV / "image_answers.json", 'w') as arquivo: 
        json.dump(image_answers, arquivo)


def exporta_questoes_imagem(image_questions):
    with open(PASTA_COV / "image_questions.json", 'w') as arquivo: 
        json.dump(image_questions, arquivo)


def exporta_resultado_cov(resultados):
    with open(PASTA_COV / "results_cov.json", 'w') as arquivo: 
        json.dump(resultados, arquivo)


def exporta_resultado_cov_pos(resultados):
    with open(PASTA_COV / "results_cov_pos.json", 'w') as arquivo:
        json.dump(resultados, arquivo)


def carrega_resultado_cov():
    with open(PASTA_COV / "results_cov.json", 'r') as arquivo:
        lista_dados = json.load(arquivo)

    lista_id_imagem = []
    lista_descricoes = []

    for dado in lista_dados:
        lista_id_imagem.append(dado['id_imagem'])
        lista_descricoes.append(dado['description'])

    return lista_id_imagem, lista_descricoes


def exporta_resultado_cot(resultados):
    with open(PASTA_COT / "results_cot.json", 'w') as arquivo: 
        json.dump(resultados, arquivo)


def exporta_resultado_few_shot(resultados):
    with open(PASTA_FEW_SHOT / "results_few_shot.json", 'w') as arquivo: 
        json.dump(resultados, arquivo)


def exporta_resultado_qwen_isolado(resultados):
    with open(PASTA_QWEN_ISOLADO / "results_qwen_isolado.json", 'w') as arquivo: 
        json.dump(resultados, arquivo)


def exporta_resultado_qwen_isolado_generico(resultados):
    with open(PASTA_QWEN_ISOLADO / "results_qwen_isolado_generico.json", 'w') as arquivo: 
        json.dump(resultados, arquivo)


def carrega_respostas_imagem( ):
    with open(PASTA_COV / "image_answers.json", 'r') as arquivo:
        lista_dados = json.load(arquivo)

    lista_id_imagem = []
    lista_respostas = []

    for dado in lista_dados:
        lista_id_imagem.append(dado ['id_imagem'])
        lista_respostas.append(dado['answers'])
    
    return lista_id_imagem, lista_respostas

def carrega_questoes_imagem():
    with open(PASTA_COV / "image_questions.json", 'r') as arquivo:
        lista_dados = json.load(arquivo)

    lista_id_imagem = []
    lista_questoes = []

    for dado in lista_dados:
        lista_id_imagem.append(dado ['id_imagem'])
        lista_questoes.append(dado['questions'])

    return lista_id_imagem, lista_questoes
       
    
def carrega_dados_vqa():
    # primeiro parametro é o diretório com nome do arquivo
    # 'r' é a marcação de leitura no arquivo
    with open(RAIZ / "dados_vqa.json", 'r') as arquivo: 
        lista_dados = json.load(arquivo)

    # as listas abaixo armazenam os dados correspondentes de todas as imagens...
    lista_id_imagem = []
    lista_sujeito = []
    lista_carac_fisicas = []
    lista_carac_nao_fisicas = []

    # percorre os dados de todas as imagens retornados pelo JSON
    for dado in lista_dados:
        lista_id_imagem.append(dado['id_imagem'])
        lista_sujeito.append(dado['sujeito'])
        lista_carac_fisicas.append(dado['carac_fisicas'])
        lista_carac_nao_fisicas.append(dado['carac_nao_fisicas'])

    return lista_id_imagem, lista_sujeito, lista_carac_fisicas, lista_carac_nao_fisicas


def carrega_paragrafos_viida():
    with open(RAIZ / "paragraphs.json", 'r') as arquivo: 
        lista_dados = json.load(arquivo)

    lista_id_imagem = []
    lista_paragrafos = []

    for dado in lista_dados:
        lista_id_imagem.append(dado['image_id'])
        lista_paragrafos.append(dado['paragraph'])

    return lista_id_imagem, lista_paragrafos