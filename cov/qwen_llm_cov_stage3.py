import os
import sys
from pathlib import Path
import re

# __file__ = caminho deste script
# .resolve(), caminho absoluto
# .parent, pasta do script (cov)
# .parent, pasta acima = RAIZ
RAIZ = Path(__file__).resolve().parent.parent

# Faz o Python enxergar o json_process.py, que está na raiz.
sys.path.insert(0, str(RAIZ))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig
import json_process
import medicao  # medição de tempo e VRAM (ver medicao.py)

# ID do modelo no Hugging Face Hub (repositório online de modelos treinados)
#MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_ID = "Qwen/Qwen3-8B"
# Máximo de tokens de saída produzidos pelo modelo
MAX_NEW_TOKENS = 1024

# Função para carregar o modelo
def carrega_modelo():
    # Configuração de quantização
    # Comprime cada peso do modelo para ocupar menos bits. Ideia de priorizar economia de VRAM
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, # armazena cada peso usando só 4 bits
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    # Carrega os PESOS do modelo do Hugging Face Hub e os "encaixa" na arquitetura definida pela classe AutoModelForCausalLM da biblioteca transformers.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto", # Decide automaticamentecomo distribuir as camadas do modelo entre GPU(s) e CPU disponíveis
    )

    # AutoTokenizer detecta automaticamente qual processamento esse modelo específico precisa para processar os dados de entrada
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    return model, tokenizer


# Função com prompt utilizado
def prompt (questoes_respostas, paragrafo_VIIDA):
    return f"""* Persona: You are an expert in audio description for people with visual impairments, specialized in webinar contexts.
Your task is to produce the final, corrected audio description paragraph by reconciling a preliminary draft with a set of independently verified facts about the image.

* Style:
- LENGTH: approximately 125 to 280 characters. Use the present tense, neutral language, no opinions.
- The paragraph always has these sentences, in this order, with these exact forms:
    1. "A/An <age> <skin> <gender> with a <expression> facial expression."
    2. Physical features: "He/She has [present features]." Combine ONLY the available physical features (hair, eyes, facial hair) using commas and "and". 
       - Omit missing features entirely. Never mention a feature you do not have.
       - Correct examples: "He has brown eyes.", "She has long black hair and brown eyes.", "He has short gray hair, brown eyes and a short gray beard."
       - If bald: "He is bald, has [present features]." (e.g., "He is bald and has blue eyes.", or just "He is bald.").
    3. "He/She is wearing <worn items>." (one single sentence; omit it only if there are no worn items).
    4. "In the background there is/are <objects>." (mandatory, always the last sentence).

* Restrictions:
- Never use "image of", "the photo shows" or environment labels (e.g., "office", "library"); describe only concrete objects.
- Never use "no", "none", "without", "absent" or their variations (e.g., never "no beard"). Describe only what is present.
- Never write placeholders or analysis words such as "unspecified", "unknown", "N/A", "present", or "SKIP". 
- NEVER invent colors (e.g., "white eyes") to fill a missing attribute. NEVER use phrases like "unspecified eyes", "no facial hair", or "unspecified facial hair". If a feature is absent or removed, act as if it does not exist. This applies especially to women: their drafts and facts almost never mention facial hair, so a woman's sentence 2 never says anything about facial hair (e.g., "She has long black hair and brown eyes.").
- Use "An" before a vowel sound ("An elderly white man").
- Write in English. Output exactly three blocks, in this order: <analysis>, <final_values>, <final_paragraph>.

* Reconciliation Rules:
1. A Verified Fact overrides the draft ONLY in the dimension it asks about: a fact about a color replaces only the color word; length, type, pattern and the other items of the sentence stay (e.g., draft "a white and black shirt and tie", shirt color "White" -> "a white shirt and a tie").
2. Anything without a related Verified Fact is kept unchanged, with all its adjectives. The absence of a question is NOT grounds for removing it.
3. "Absent." removes the item (write nothing about it). "Yes.", "Present" or a color value confirm the item, which keeps its draft adjectives and MUST appear.
4. Invalid facts: an answer that does not answer its own question (e.g., a background description given to a shirt color question) is ignored.
5. Subject: age range and skin color are copied word for word from the beginning of the draft; if the draft has no age range, write only "<skin> <gender>". The words "white", "black" and "brown" right before "man"/"woman"/"boy"/"girl" are SKIN colors: never verified, corrected or removed, even when the same word is also an eye, hair or clothing color. The gender word and all pronouns ALWAYS follow the gender fact (e.g., draft "girl", fact "Boy" -> "A white boy", "He").
6. Expression: always "with a <expression> facial expression", never a verb. A fact "speaking" or "talking" is ignored (keep the draft expression).
7. Hair: if ANY hair fact (color, length or "Does the person have hair") answers "Bald." or "Absent.", the person is bald and the draft hair color and length are discarded. A fact "Has <length> <color> hair." gives hair=<length> <color>, even if the draft said bald. "Not verifiable." or no fact: keep the draft hair.
8. Facial hair is independent of the hair: being bald NEVER removes a beard or a mustache.
    - Mustache AND beard (neither removed): write ONE item, "<length> <color> beard" (the beard's color and length, from the facts or else the draft).
    - Only a mustache: write "a <color> mustache".
    - None: the facial hair slot is SKIP.
9. Worn items: ONE list containing, in this order, the garments (larger first), makeup, then the accessories.
    - Garments with patterns: "a red blouse with a floral pattern", never "a red with floral pattern blouse".
    - Makeup is kept unless its fact is "Absent."; a fact "Yes." confirms it, and "makeup" MUST be written in the worn items, right after the garments.
    - Accessories come from (1) their specific fact, (2) the accessories answer, (3) the draft. EVERY item of the accessories answer is included with its color, even if the draft has no accessories ([ADDED]). An accessory confirmed by its specific fact is kept even if the accessories answer omits it. "Headphones" + specific fact "White" -> "white headphones". An accessories answer "none" only means that no NEW accessory was found.
    - All worn items go in the single "is wearing" sentence. NEVER write a second sentence for accessories (never "He is wearing black glasses." after the clothing sentence, never "She has white earbuds.").
10. Background: taken from the background fact and rewritten as "In the background there is/are ..." (e.g., "Behind the person, there are bookshelves with books." -> "In the background there are bookshelves with books."). If the fact is missing, "Absent.", "none" or invalid, keep the draft's concrete background objects without the environment label.

* Example:
NOTE: The example below illustrates the expected REASONING FORMAT and PROCESS only. Use it ONLY as a TEMPLATE for HOW to organize your analysis.

Preliminary Draft: "A midlife brown man with a calm expression. He has brown eyes, short brown hair, a black mustache and a short black beard. He is wearing a blue collared shirt and tie, silver glasses and a silver wristwatch. He is in an office, with a bookshelf and a potted plant in the background."

Verified Facts:
1. Is the person a man, a woman, a boy or a girl? Answer: Man
2. What is the color of the person's hair? Answer: Black
3. What is the color of the person's mustache? Answer: Black
4. What is the color of the person's beard? Answer: Black
5. What is the color of the shirt worn by the person? Answer: White
6. What color are the glasses worn by the person? Answer: Black
7. What color is the watch worn by the person? Answer: Absent.
8. What accessories is the person wearing? Answer: Black glasses, white headphones
9. What main objects are behind the person? Describe briefly the relations between the objects. Answer: Behind the person, there is a wooden bookshelf with books and a window with blinds.

<analysis>
1. Gender: man - [CONFIRMED] (fact 1)
2. Age range: midlife - [UNVERIFIED-KEEP]
3. Skin color: brown - [UNVERIFIED-KEEP] (skin color, unrelated to the brown eyes or hair)
4. Facial expression: calm - [UNVERIFIED-KEEP]
5. Eye color: brown - [UNVERIFIED-KEEP]
6. Hair color: brown - [CORRECTED: black] (fact 2)
7. Hair length: short - [UNVERIFIED-KEEP]
8. Mustache color: black - [CONFIRMED] (fact 3)
9. Beard color: black - [CONFIRMED] (fact 4)
10. Beard length: short - [UNVERIFIED-KEEP]
11. Shirt color: blue - [CORRECTED: white] (fact 5)
12. Shirt type: collared - [UNVERIFIED-KEEP]
13. Tie: tie - [UNVERIFIED-KEEP] (fact 5 is about the shirt only)
14. Glasses color: silver - [CORRECTED: black] (fact 6)
15. Watch: silver wristwatch - [REMOVED] (fact 7)
16. Accessory "black glasses": already in the draft - [CONFIRMED] (fact 8)
17. Accessory "white headphones": not mentioned in the draft - [ADDED: white headphones] (fact 8)
18. Background: bookshelf, potted plant - [CORRECTED: wooden bookshelf with books, window with blinds; environment label and potted plant removed] (fact 9)
</analysis>

<final_values> subject=midlife brown man; expression=calm; hair=short black; eyes=brown; facial hair=short black beard; worn items=white collared shirt, tie, black glasses, white headphones; background=wooden bookshelf with books, window with blinds</final_values>

<final_paragraph>
A midlife brown man with a calm facial expression. He has short black hair, brown eyes and a short black beard. He is wearing a white collared shirt, a tie, black glasses and white headphones. In the background there are a wooden bookshelf with books and a window with blinds.
</final_paragraph>

Notice that: the unverified age, skin color ("brown", even though "brown" is also the eye color), expression and eye color were kept; only the color words of the hair and the shirt changed, while "short", "collared" and the unverified tie stayed; the absent watch was removed; the mustache and the beard became one "short black beard", which appears in sentence 2; the added headphones are in the same "is wearing" sentence as the garments; the environment label and the unverified plant were removed.

Second example (bald with facial hair, gender correction, no age range, makeup, accessories added to a draft without accessories):
Preliminary Draft: "A white girl with surprised expression. She has brown eyes and short brown hair. She has brown mustache and short brown beard. She is wearing a green sweater and makeup. She is in the living room, with a clock in the background."
Facts: gender "Boy" (1); expression "Serious" (2); hair color "Absent." (3); hair length "Bald" (4); mustache color "Gray" (5); beard color "Gray" (6); makeup "Absent." (7); accessories "Black glasses, white earbuds" (8); background "Bookshelves with books behind the person" (9).
Analysis: gender girl [CORRECTED: boy] (1); skin white [UNVERIFIED-KEEP] (no age line: the draft has no age range); expression surprised [CORRECTED: serious] (2); eyes brown [UNVERIFIED-KEEP]; hair short brown [CORRECTED: bald] (3, 4); mustache brown [CORRECTED: gray] (5); beard color brown [CORRECTED: gray] (6); beard length short [UNVERIFIED-KEEP]; sweater green [UNVERIFIED-KEEP]; makeup [REMOVED] (7); "black glasses" [ADDED] (8); "white earbuds" [ADDED] (8); background clock [CORRECTED: bookshelves with books] (9).
<final_values> subject=white boy; expression=serious; hair=bald; eyes=brown; facial hair=short gray beard; worn items=green sweater, black glasses, white earbuds; background=bookshelves with books</final_values>
<final_paragraph>
A white boy with a serious facial expression. He is bald, has brown eyes and a short gray beard. He is wearing a green sweater, black glasses and white earbuds. In the background there are bookshelves with books.
</final_paragraph>

Third example (makeup confirmed; nothing mentions the eyes or any facial hair):
Preliminary Draft: "A white woman with surprised expression. She has long black hair. She is wearing a black blouse, makeup and silver earrings. She is in the office, with a wall in the background."
Facts: gender "Woman" (1); expression "Serious" (2); hair color "Black" (3); hair length "Long" (4); blouse color "Black" (5); makeup "Yes." (6); accessories "Silver earrings" (7); background "Behind the person, there is a white wall." (8). No fact and no draft sentence mention the eyes or any facial hair.
<final_values> subject=white woman; expression=serious; hair=long black; worn items=black blouse, makeup, silver earrings; background=white wall</final_values>
<final_paragraph>
A white woman with a serious facial expression. She has long black hair. She is wearing a black blouse, makeup and silver earrings. In the background there is a white wall.
</final_paragraph>
Notice that: the makeup confirmed by fact 6 ("Yes.") is written in the worn items, right after the garments; the eyes and facial hair keys are omitted from <final_values> because nothing mentions them, so sentence 2 is only "She has long black hair."

* Verified Facts:
The following questions were answered independently by a Vision-Language Model that directly observed the actual image. These answers take precedence over the Preliminary Draft whenever there is a direct conflict, and only in the dimension each question asks about:
{questoes_respostas}

* Preliminary Draft:
This is your baseline. Some of its content may not have been covered by the Verified Facts; that content must be kept.
"{paragrafo_VIIDA}"

*Instruction:
Work through the following steps. Steps 1 and 2 go inside <analysis> tags (one line per attribute, ending in [CONFIRMED], [CORRECTED: <value>], [REMOVED], [UNVERIFIED-KEEP] or [ADDED: <item>], followed by "(fact N)" when a Verified Fact was used). Step 3 goes inside <final_values> tags. Step 4 goes inside <final_paragraph> tags.

- Step 1: Go through the Preliminary Draft sentence by sentence, starting with the subject (age range, skin color, gender), and list every attribute, one per line. Each dimension of an item is its own line (e.g., "Shirt color" and "Shirt type"; "Beard color" and "Beard length"), and each item of a sentence listing several items is its own line. Then write one line for EACH item of the accessories answer ([CONFIRMED], [CORRECTED: <value>] or [ADDED: <item>]).
- Step 2: Check that every Verified Fact is cited by number in at least one line.
- Step 3: Write <final_values> with the available slots: subject, expression, hair, eyes, facial hair, worn items, background. Every analysis line that is not [REMOVED] goes into its slot. CRITICAL: If a slot has no value, DO NOT write its key at all. (e.g., if eyes are removed or unverified without a draft value, do not write "eyes=SKIP"; simply omit the "eyes=" key entirely from the list).
- Step 4: Write <final_paragraph> using the four sentence forms of the Style section. For sentence 2, use ONLY the physical feature keys that actually appear in your <final_values> tag. Check that: (a) skin color and gender are in sentence 1; (b) worn items are in the single "is wearing" sentence; (c) the last sentence starts with "In the background there".

Follow all guidelines and restrictions above."""


def concatena_questoes_respostas(questoes, respostas):
    lista_questoes_img = questoes.strip().split("\n")
    lista_respostas_img = respostas.strip().split("\n")

    pares_aprovados = []
    resultado = ""

    # Compila a regra de busca de incertezas
    UNSURE = re.compile(
        r"not visible|cannot be (?:determined|seen)|can'?t (?:be )?(?:see|seen)|unclear|unknown|"
        r"obscured|not verifiable|unable to|hard to tell|not clear|impossible to",
        re.I,
    )

    for questao, resposta in zip(lista_questoes_img, lista_respostas_img):
        questao_limpa = questao.strip() 
        resposta_limpa = resposta.strip()

        # Verifica se a resposta possui uma numeração no formato "n. "
        if ". " in resposta_limpa:
            resposta_limpa = resposta_limpa.split(". ", 1)[1]

        # Faz o mesmo para pergunta
        if ". " in questao_limpa:
            questao_limpa = questao_limpa.split(". ", 1)[1]
        
        # Checa se a resposta tem termos de "Not verifiable"
        if UNSURE.search(resposta_limpa):
            continue 

        # Guarda o par aprovado
        pares_aprovados.append((questao_limpa, resposta_limpa))

    contador = 1
    
    # Numera novamente
    for q, r in pares_aprovados:
        resultado += str(contador) + ". " + q + " Answer: " + r + "\n"
        contador += 1

    resultado = resultado.strip()

    return resultado


# Função que envia o prompt elaborado ao modelo e capta sua resposta
def executa_prompt(model, tokenizer, prompt_text):
    # Estruturação da mensagem para formato padrão da Hugging Face: uma lista de mensagens, 
    # cada uma com "role" (quem fala) e "content" que contém o conteúdo do prompt
    messages = [
        {
            "role": "user",
            "content": prompt_text,
        }
    ]

    # apply_chat_template converte a estrutura de mensagens acima em uma ÚNICA STRING formatada exatamente do jeito que o modelo foi treinado para receber
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    # Tokenizer tokeniza o texto 
    # return_tensors="pt" faz isso já sair no formato de TENSOR do PyTorch (a estrutura numérica multidimensional que a GPU processa eficientemente)
    # .to("cuda") move esses tensores para a GPU, onde o modelo está carregado
    inputs = tokenizer(text=[text], return_tensors="pt").to("cuda")

    # Geração de texto tokenizado: modelo gera tokens de saída até, no máximo, o limite estabelecido.
    # generated_ids sai contendo o PROMPT INTEIRO + a RESPOSTA, tudo concatenado 
    generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,)

    generated_ids_trimmed = []  # cria uma lista vazia

    # Itera sobre cada sequência de entrada tokenizada (inputs.input_ids) e sequência de saída tokenizada correspondente (generated_ids)
    # Em caso de envio de apenas um prompt, esse for abaixo faz apenas uma iteração
    for in_ids, out_ids in zip(inputs.input_ids, generated_ids): # percorre cada par de [input, output gerado] 
        tamanho_do_prompt = len(in_ids) # pega o tamanho do prompt enviado tokenizado
        resposta_apenas = out_ids[tamanho_do_prompt:] # faz um "slice" da saída completa tokenizada retirando o prompt de entrada
        generated_ids_trimmed.append(resposta_apenas) 

    # batch_decode converte tudo de volta para texto, removendo também tokens especiais 
    # internos (como marcadores de início/fim) que não devem aparecer na saída final para o usuário
    output_text = tokenizer.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True, #ignorar os marcadores
        clean_up_tokenization_spaces=False, 
    )

    resultado = output_text[0] # Saída do modelo

    return resultado


# Função para extrair somente a descrição final feita pela LLM em relação à todo o conteúdo da saída
def extrai_descricao(texto):
    inicio_tag = "<final_paragraph>"
    fim_tag = "</final_paragraph>"

    # find retorna a posição onde a string começa no texto, (se não achar, retorna -1)
    inicio = texto.lower().find(inicio_tag.lower()) 

    if inicio != -1: # Se encontrou a tag de abertura
        inicio += len(inicio_tag) # Queremos saber a posição após o fim da tag de abertura, pois, logo depois, estão as perguntas

        fim = texto.lower().find(fim_tag.lower(), inicio) # O segundo parâmetro indica de onde começar a procurar a tag de fim

        if fim != -1: # Se achou a tag de fim
            return texto[inicio:fim].strip() # "Fatia" o texto para pegar o conteúdo entre as tags

        # Tag de abertura encontrada, mas sem fechamento
        return texto[inicio:].strip()

    return texto.strip() # Se não encontrou as tags, retorna tudo


def main():
    model, tokenizer = carrega_modelo()

    # Carrega do arquivo JSON todas as respostas da etapa 2 do COV
    lista_id_imagem, lista_respostas = json_process.carrega_respostas_imagem()
    # Carrega do arquivo JSON todas as perguntas da etapa 1 do COV
    _, lista_questoes = json_process.carrega_questoes_imagem() 
    # Carrega do arquivo JSON todos os parágrafos descritivos produzidos pelo VIIDA
    _, lista_paragrafos_VIIDA = json_process.carrega_paragrafos_viida()

    image_descriptions = []

    for id_imagem, questoes, respostas, paragrafo_VIIDA in zip (lista_id_imagem, lista_questoes, lista_respostas, lista_paragrafos_VIIDA):

        questoes_respostas = concatena_questoes_respostas(questoes, respostas) 

        prompt_text = prompt(questoes_respostas, paragrafo_VIIDA)

        resultado = executa_prompt (model, tokenizer, prompt_text)

        descricao = extrai_descricao(resultado)
        
        print("Imagem", id_imagem, ":\n", descricao) 
        print("---")

        paragrafos_finais = {
            "id_imagem": id_imagem,
            "description": descricao
        }

        image_descriptions.append(paragrafos_finais)

        torch.cuda.empty_cache()

    # Exporta os parágrafos descritivos finais para um arquivo JSON denominado results_cov.json
    json_process.exporta_resultado_cov(image_descriptions)

if __name__ == "__main__":
    main()
