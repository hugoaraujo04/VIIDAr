import os
import sys
from pathlib import Path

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
MAX_NEW_TOKENS = 768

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
def prompt(carac_fisicas, carac_nao_fisicas):
    return f"""* Persona: You are an analytical expert in visual verification.
Your task is to critically analyze preliminary visual observations of a webinar image showing a person in the foreground, and generate a structured list of verification questions.
These questions will be sent to a Vision-Language Model (VLM) to verify the accuracy of the information against the current image.

* Guidelines for developing the questions:
1. Do not consider or infer any attribute that is not explicitly present in the observation text.
2. Never ask about a dimension of an item that was not explicitly described, even if the item itself was mentioned (e.g., if only the shirt's color is stated, do not ask about its type or pattern).
3. One attribute per question. No compound questions.
4. Whenever possible, phrase questions in an open-ended way to prevent the VLM from simply agreeing with the question (e.g., ask "What is the person's hair color?" instead of "Does the person have blonde hair?").
5. If an attribute describes a binary or atypical condition (e.g., "is bald"), you must still generate a verification question addressing that exact condition.
6. Do not ask about the classification of the environment/setting (e.g., whether it is an office, a library); only ask about concrete background objects and their spatial relations, using the fixed final question.
7. Do not ask questions about age range and skin color.
8. Do not ask questions that involve counting elements.
9. When an item is described with a qualifier (color, length, type), ask about EACH qualifier, never only about the item's presence (e.g., for "gray mustache" ask "What is the color of the person's mustache?", never "Does the person have a mustache?"). The VLM reports by itself when the item does not exist.
10. Ask a presence question ("Is the person wearing ...?") only for items stated without any qualifier, such as "makeup" or a bare "tie".
11. A single observation line may describe several items (e.g., "a white shirt and tie and blue tie"). Split the line into items and create questions for EACH of them. Repeated mentions of the same item ("tie" and "blue tie") are one item: use the most detailed one.
12. Makeup is an item like any other: whenever it is mentioned, ask "Is the person wearing makeup?".

* Fixed questions:
- FIRST (always): "Is the person a man, a woman, a boy or a girl?"
- ACCESSORIES (always, even when no accessory is mentioned in the observations): "What accessories is the person wearing?"
- LAST (always): "What main objects are behind the person? Describe briefly the relations between the objects."

* Example (illustrating the expected reasoning and behavior):
NOTE: The example below illustrates the expected REASONING FORMAT and PROCESS only. Use it ONLY as a TEMPLATE for HOW to organize your analysis.

Preliminary Observations:
- Physical Characteristics: ["A young black man with confused expression.", "The man has green eyes.", "The man is bald.", "The man has gray mustache.", "The man has short gray beard."]
- Clothing and Setting: ["The man is wearing a white shirt and tie and blue tie.", "The man is wearing makeup.", "The man is wearing black glasses.", "The man is in the kitchen, with a refrigerator in the background."]

<analysis>
1. Subject type: man - [INCLUDE: fixed question]
2. Age range: young - [DISCARD: age range is never verified]
3. Skin color: black - [DISCARD: skin color is never verified]
4. Facial expression: confused - [INCLUDE]
5. Eye color: green - [INCLUDE]
6. Hair condition: bald - [INCLUDE: binary/atypical condition]
7. Mustache color: gray - [INCLUDE: qualifier, not presence]
8. Beard color: gray - [INCLUDE: qualifier, not presence]
9. Beard length: short - [INCLUDE: qualifier, not presence]
10. Shirt color: white - [INCLUDE]
11. Tie color: blue - [INCLUDE: "tie" and "blue tie" are the same item, asked once]
12. Makeup: present - [INCLUDE: item without qualifier, presence question]
13. Glasses color: black - [INCLUDE]
14. Environment: kitchen - [DISCARD: environment type is never asked]
15. Accessories: fixed question - [INCLUDE: fixed question, always asked]
16. Background objects: refrigerator - [INCLUDE: fixed question]
</analysis>

<final_questions>
1. Is the person a man, a woman, a boy or a girl?
2. What is the person's facial expression?
3. What is the color of the person's eyes?
4. Does the person have hair, or are they bald?
5. What is the color of the person's mustache?
6. What is the color of the person's beard?
7. What is the length of the person's beard?
8. What is the color of the shirt worn by the person?
9. What is the color of the tie worn by the person?
10. Is the person wearing makeup?
11. What color are the glasses worn by the person?
12. What accessories is the person wearing?
13. What main objects are behind the person? Describe briefly the relations between the objects.
</final_questions>


Notice that every explicit attribute in the observations was converted into its own precise, separate question, except age range, skin color and environment type, which were discarded. The line "a white shirt and tie and blue tie" produced two items (shirt and tie), and the tie was asked only once. The mustache and the beard were asked about their qualifiers (color, length), not about their presence. Makeup, having no qualifier, received a presence question. There is a question about the color of EACH garment and accessory. The accessories question was asked even though it does not replace the specific question about the glasses color. The three fixed questions (gender, accessories, background objects) appear in every list, in this order.

* Preliminary Observations:
- Physical Characteristics: {carac_fisicas}
- Clothing and Setting: {carac_nao_fisicas}

* Instruction:
Work through the following steps explicitly, inside <analysis> tags, using the same format as the example above (one line per attribute, ending in [INCLUDE], [INCLUDE: <reason>] or [DISCARD: <reason>]).

- Step 1: Go through the Physical Characteristics field, line by line, then the Clothing and Setting field, line by line. Split each line into its items, and for each item extract every explicit attribute and its stated value (one analysis line per attribute), following the guidelines above. Mark age range, skin color and environment type as [DISCARD: <reason>]. Then add one line for each fixed question (gender, accessories, background objects).
- Step 2: Double-check that every [INCLUDE] line has a corresponding question in your final list, that no garment, accessory, facial hair or makeup mentioned in the observations was left without a question, and that the three fixed questions are present.
- Step 3: Write the final numbered list of questions inside <final_questions> tags. Always start with "Is the person a man, a woman, a boy or a girl?" as question 1, always place "What accessories is the person wearing?" as the second-to-last question, and always end with "What main objects are behind the person? Describe briefly the relations between the objects." as the last question. Use the word "person" to refer to the individual.

Provide the <analysis> block followed by the <final_questions> block — nothing else outside these tags."""



# Função para decompor a lista de caracteristicas do VQA em uma string numerada característica por característica
def decompoe_lista_caracteristicas(lista):
    resultado: str = ""

    for i in range(len(lista)): # Para cada caracteristica contida na lista de características
        numero_linha = i+1 # +1 para começar do "1" e não do "0"
        caracteristica = lista[i]
        resultado += str(numero_linha) + ". " + caracteristica + "\n"

    resultado = resultado.strip() # Remove o ultimo /n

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
    generated_ids = model.generate(**inputs, max_new_tokens = MAX_NEW_TOKENS, do_sample=False,)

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


# Função para extrair somente as perguntas feitas pela LLM em relação à todo o conteúdo da saída
def extrai_questoes(texto):
    inicio_tag = "<final_questions>"
    fim_tag = "</final_questions>"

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

    # Carrega do arquivo JSON todas as observações extraídas da etapa de VQA do VIIDA
    lista_id_imagem, lista_sujeito, lista_carac_fisicas, lista_carac_nao_fisicas = json_process.carrega_dados_vqa()

    image_questions = []

    for id_imagem, sujeito, carac_fisicas, carac_nao_fisicas in zip (lista_id_imagem, lista_sujeito, lista_carac_fisicas, lista_carac_nao_fisicas):

        str_carac_fisicas = decompoe_lista_caracteristicas(carac_fisicas)

        str_carac_nao_fisicas = decompoe_lista_caracteristicas(carac_nao_fisicas)

        prompt_text = prompt(str_carac_fisicas, str_carac_nao_fisicas)

        resultado = executa_prompt (model, tokenizer, prompt_text)
        
        print("Imagem", id_imagem, ":\n", resultado) 
        print("---")

        questoes = extrai_questoes(resultado)

        dados_image_questions = {
            "id_imagem":id_imagem,
            "questions": questoes
        }

        image_questions.append(dados_image_questions)

        torch.cuda.empty_cache()

    # Exporta perguntas elaboradas para um arquivo JSON denominado image_questions
    json_process.exporta_questoes_imagem(image_questions)

if __name__ == "__main__":
    main()