import re
import sys
import json
from pathlib import Path

# __file__ = caminho deste script
# .resolve(), caminho absoluto
# .parent, pasta do script (teste_pele)
# .parent, pasta acima = RAIZ
RAIZ = Path(__file__).resolve().parent.parent

# Faz o Python enxergar o json_process.py, que está na raiz.
sys.path.insert(0, str(RAIZ))

import json_process

# Compara a cor da pele do VIIDA e das respostas da VLM (modos "lista" e "livre") com a das descrições de referência.
# Não usa modelo: lê os JSONs gerados por teste_pele_vlm.py.
# Os termos são agrupados nas três classes do VIIDA (white, black, brown), tratando como equivalentes os sinônimos
# de um mesmo tom (ex.: "fair", "white", "caucasian" -> white). Na VLM livre, "light brown" é agrupado como brown.
# Termos sem classe contam como erro.

PASTA = RAIZ / "teste_pele"

# Trecho de regex com as palavras de pessoa que aparecem nas referências depois do termo de pele.
# (?: ... ) agrupa as alternativas sem "guardar" o que foi encontrado; o "|" significa "ou".
# Ou seja, este trecho casa com "man" ou "woman" ou "boy" ou ... ou "adult".
PESSOA = r"(?:man|woman|boy|girl|person|male|female|adult)"

# Agrupamento dos termos nas três classes: cada termo (chave) aponta para a sua classe (valor)
CLASSES = {
    "white": "white", "fair": "white", "light": "white", "pale": "white", "clear": "white", "caucasian": "white",
    "brown": "brown", "tan": "brown", "tanned": "brown", "olive": "brown", "medium": "brown",
    "light brown": "brown", "dark brown": "brown", "medium brown": "brown",
    "black": "black", "dark": "black",
}

# Palavras que os padrões abaixo podem capturar por engano no lugar da cor (ex.: "his skin")
PALAVRAS_IGNORADAS = ["his", "her", "the", "a"]


# Função para extrair o termo de cor da pele de uma descrição de referência, exatamente como foi escrito.
# Se a descrição tiver mais de uma forma, vale a que aparece primeiro no texto.

# Como ler os padrões (regex) usados abaixo:
#   \b       -> fronteira de palavra (início ou fim de uma palavra), evita casar "fair" dentro de "unfair"
#   \w+      -> uma palavra (uma ou mais letras/números seguidos)
#   [- ]     -> um hífen OU um espaço
#   ( ... )  -> o que estiver entre parênteses é "capturado": é o pedaço do texto que a função devolve (group(1))
#   (?: ...) -> agrupa sem capturar
#   {0,2}    -> o item anterior pode aparecer de 0 a 2 vezes
def termo_referencia(texto):
    texto = texto.lower()

    padroes = [
        # 1) "<cor> skin" ou "<cor>-skin": captura a palavra antes de "skin" (ex.: "with fair skin" -> "fair")
        r"\b(\w+)[- ]skin\b",

        # 2) "his skin is <cor>" ou "her skin is <cor>": captura a palavra depois de "is" (ex.: "his skin is fair" -> "fair")
        r"\b(?:his|her) skin is (\w+)",

        # 3) "<cor>-skinned": captura a palavra antes de "-skinned" (ex.: "fair-skinned" -> "fair")
        r"\b(\w+)-skinned\b",

        # 4) "<cor> <até duas palavras> <pessoa>": captura white/black/brown/caucasian quando vem antes de uma
        #    palavra de pessoa, aceitando até duas palavras no meio
        #    (ex.: "a white man" -> "white"; "a brown middle-aged man" -> "brown"; "a brown indian woman" -> "brown")
        #    [\w-]+ é uma palavra que pode ter hífen ("middle-aged")
        r"\b(white|black|brown|caucasian)(?: [\w-]+){0,2} " + PESSOA + r"\b",
    ]

    termo = None
    posicao_termo = len(texto) # Posição do termo encontrado mais cedo no texto (começa no fim do texto)

    for padrao in padroes:
        busca = re.search(padrao, texto) # Procura a primeira ocorrência do padrão no texto (None se não achar)

        if busca is None:
            continue

        palavra = busca.group(1) # Pedaço capturado pelos parênteses do padrão

        if palavra in PALAVRAS_IGNORADAS:
            continue

        # busca.start() é a posição do texto onde a ocorrência começa; fica com a que aparece primeiro
        if busca.start() < posicao_termo:
            termo = palavra
            posicao_termo = busca.start()

    return termo


# Função para extrair o termo de cor da pele do início do parágrafo do VIIDA ("A midlife white man ...")
# Padrão: "a" ou "an", depois uma palavra opcional (a faixa etária, ex.: "midlife"), depois a cor capturada
# (white, black ou brown) e, por fim, man/woman/boy/girl.
#   an?        -> "a" seguido de um "n" opcional, ou seja, "a" ou "an"
#   (?:\w+ )?  -> uma palavra seguida de espaço, opcional (o "?" depois do grupo torna o grupo inteiro opcional)
# re.match só procura no início do texto (o termo de pele do VIIDA está sempre na primeira frase)
def termo_viida(paragrafo):
    busca = re.match(r"an? (?:\w+ )?(white|black|brown)\b (?:man|woman|boy|girl)", paragrafo.lower())

    if busca is None:
        return None

    return busca.group(1)


# Função para limpar a resposta da VLM: minúsculas, sem espaços e ponto final nas pontas e sem a palavra "skin"
# no fim (ex.: "Light skin." -> "light")
def termo_vlm(resposta):
    texto = resposta.lower().strip(" .")

    # Remove " skin", "-skin", " skinned" ou "-skinned" do fim da resposta
    #   (ned)? -> "ned" opcional (para "skinned")
    #   $      -> fim do texto (só remove se estiver no final)
    texto = re.sub(r"[- ]skin(ned)?$", "", texto)

    return texto


# Função para agrupar um termo em uma das três classes. Termos sem classe devolvem None
def classe(termo):
    if termo in CLASSES:
        return CLASSES[termo]

    return None


# Função para carregar as respostas de um modo da VLM (devolve None se o arquivo ainda não existir)
def carrega_vlm(modo):
    arquivo = PASTA / ("results_teste_pele_" + modo + ".json")

    if not arquivo.exists():
        return None

    with open(arquivo, 'r') as f:
        dados = json.load(f)

    respostas = {}
    for dado in dados:
        respostas[dado["id_imagem"]] = termo_vlm(dado["resposta_vlm"])

    return respostas


# Função para contar quantas vezes cada termo aparece e imprimir, do mais frequente para o menos frequente
def imprime_contagem(termos):
    contagem = {}
    for termo in termos:
        if termo in contagem:
            contagem[termo] = contagem[termo] + 1
        else:
            contagem[termo] = 1

    pares = []
    for termo in contagem:
        pares.append((contagem[termo], str(termo)))
    pares.sort(reverse=True) # Ordena pelo total, do maior para o menor

    for total, termo in pares:
        print("  " + termo.ljust(14) + str(total))


# Função para imprimir a acurácia de cada sistema e, em relação ao VIIDA, as imagens corrigidas e estragadas.
# Um termo None (sem classe) nunca é igual ao da referência, então conta como erro
def imprime_acertos(titulo, sistemas, referencia, ids):
    print("\n" + titulo)
    print("  " + "".ljust(12) + "acurácia".rjust(16) + "corrigidas".rjust(12) + "estragadas".rjust(12) + "líquido".rjust(9))

    for nome in sistemas:
        termos = sistemas[nome]
        acertos = 0
        corrigidas = 0 # VIIDA errado e sistema certo
        estragadas = 0 # VIIDA certo e sistema errado

        for id_imagem in ids:
            certo = termos[id_imagem] is not None and termos[id_imagem] == referencia[id_imagem]
            viida_certo = sistemas["VIIDA"][id_imagem] == referencia[id_imagem]

            if certo:
                acertos = acertos + 1
            if certo and not viida_certo:
                corrigidas = corrigidas + 1
            if viida_certo and not certo:
                estragadas = estragadas + 1

        acuracia = "%.3f (%d)" % (acertos / len(ids), acertos)
        liquido = "%+d" % (corrigidas - estragadas)
        print("  " + nome.ljust(12) + acuracia.rjust(16) + str(corrigidas).rjust(12) + str(estragadas).rjust(12) + liquido.rjust(9))


def main():
    lista_id_imagem, lista_paragrafos = json_process.carrega_paragrafos_viida()

    with open(RAIZ / "referencias_formatado.json", 'r') as arquivo:
        referencias = json.load(arquivo)

    # Termo da referência de cada imagem. A referência é indexada pelo id sem a extensão ".jpg"
    # (ex.: "abc#120.jpg" -> "abc#120"); usa a primeira descrição da imagem que informa a cor
    referencia = {}
    for id_imagem in lista_id_imagem:
        id_sem_extensao = id_imagem.rsplit(".", 1)[0]
        referencia[id_imagem] = None

        for texto in referencias[id_sem_extensao]:
            termo = termo_referencia(texto)
            if termo is not None:
                referencia[id_imagem] = termo
                break

    # Termos literais de cada sistema
    literais = {}
    literais["VIIDA"] = {}
    for i in range(len(lista_id_imagem)):
        literais["VIIDA"][lista_id_imagem[i]] = termo_viida(lista_paragrafos[i])

    for modo in ["lista", "livre"]:
        respostas = carrega_vlm(modo)
        if respostas is not None:
            literais["VLM " + modo] = respostas

    # Só entram na comparação as imagens cuja referência informa a cor da pele
    ids = []
    sem_cor = []
    for id_imagem in lista_id_imagem:
        if referencia[id_imagem] is not None:
            ids.append(id_imagem)
        else:
            sem_cor.append(id_imagem)

    print("Imagens com cor da pele na referência:", len(ids), "de", len(lista_id_imagem))
    print("Referências sem cor da pele:", sem_cor)

    print("\nTermos usados nas referências:")
    termos_referencia = []
    for id_imagem in ids:
        termos_referencia.append(referencia[id_imagem])
    imprime_contagem(termos_referencia)

    if "VLM livre" in literais:
        print("\nRespostas da VLM livre:")
        termos_livre = []
        for id_imagem in lista_id_imagem:
            termos_livre.append(literais["VLM livre"][id_imagem])
        imprime_contagem(termos_livre)

    # Termos agrupados nas três classes (termos sem classe ficam None e contam como erro)
    referencia_classe = {}
    for id_imagem in ids:
        referencia_classe[id_imagem] = classe(referencia[id_imagem])

    agrupados = {}
    for nome in literais:
        agrupados[nome] = {}
        for id_imagem in ids:
            agrupados[nome][id_imagem] = classe(literais[nome][id_imagem])

    imprime_acertos("Acertos (classes white / black / brown):", agrupados, referencia_classe, ids)


if __name__ == "__main__":
    main()
