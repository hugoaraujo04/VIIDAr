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
import json_process
import medicao  # medição de tempo e VRAM (ver medicao.py)
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers import BitsAndBytesConfig

# Diretório do Dataset
DATASET_DIR = RAIZ / "webinar_dataset"
# ID do modelo no Hugging Face Hub (repositório online de modelos treinados)
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
# Máximo de tokens de saída produzidos pelo modelo
MAX_NEW_TOKENS = 1024
# Penalidades de repetição usadas nas novas tentativas quando a saída entra em loop (a 1ª tentativa é sempre a original, sem penalidade)
PENALIDADES_RETENTATIVA = [1.05, 1.1, 1.15]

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

    # Carrega os PESOS do modelo do Hugging Face Hub e os "encaixa" na arquitetura definida pela classe Qwen3VLForConditionalGeneration da biblioteca transformers.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",   # Decide automaticamentecomo distribuir as camadas do modelo entre GPU(s) e CPU disponíveis
    )

    # AutoProcessor detecta automaticamente qual processamento esse modelo específico precisa para processar os dados de entrada
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    return model, processor


# Função com prompt utilizado
def prompt (paragrafo):
    return f"""* Persona: You are an expert in audio description for people with visual impairments, specialized in webinar contexts.
Your task is to review and correct an automated audio description draft of a webinar image, using the actual image as ground truth, by reasoning step by step about each attribute.

* Style:
- LENGTH: approximately 125 to 280 characters. Use the present tense, neutral language, no opinions.
- The paragraph always has these sentences, in this order, with these exact forms:
    1. "A/An <age> <skin> <gender> with a <expression> facial expression."
    2. Physical features: "He/She has [present features]." Combine ONLY the available physical features (hair, eyes, facial hair) using commas and "and". 
       - Omit missing features entirely. Never mention a feature you do not have.
       - Correct examples: "He has brown eyes.", "She has long black hair and brown eyes.", "He has short gray hair and brown eyes.", "He has short gray hair, brown eyes and a short gray beard."
       - If bald: "He is bald, has [present features]." (e.g., "He is bald and has blue eyes.", or just "He is bald.").
       - Hair is written as "<length> <color> hair" (e.g., "short gray hair", "long black hair").
    3. "He/She is wearing <worn items>." (one single sentence; omit it only if there are no worn items).
    4. "In the background there is <object>/there are <objects>." (mandatory, always the last sentence). Use "there is" for one object and "there are" for two or more, with articles before each object (e.g., "In the background there are a bookshelf and a window with blinds.", "In the background there is a painting on the wall.").

* Restrictions:
- Never use "image of", "the photo shows" or environment labels (e.g., "office", "library", "conference room"); describe only concrete objects.
- Never use "no", "none", "without", "absent" or their variations (e.g., never "no beard", "no facial hair"). Describe only what is present.
- NEVER invent colors (e.g., "white eyes") to fill a missing attribute. NEVER use phrases like "unspecified eyes", "no facial hair", or "unspecified facial hair". If a feature is absent or removed, act as if it does not exist. This applies especially to women: their drafts and facts almost never mention facial hair, so a woman's sentence 2 never says anything about facial hair (e.g., "She has long black hair and brown eyes.").
- Never write placeholders or analysis words such as "unspecified", "unknown", "SKIP", "N/A", "present".
- Never use uncertainty or speculation ("seems", "appears", "possibly", "perhaps", "looks like"), and never "or" to present alternatives.
- Never transcribe text visible in the image (names, captions, logos, e-mails, screen content) and never describe the content of pictures, posters or screens.
- Use "An" before a vowel sound ("An elderly white man").
- Write in English. Output exactly three blocks, in this order: <analysis>, <final_values>, <final_paragraph>.

* Observation and correction rules:
1. The image is the ground truth: an attribute of the draft that you directly observe as different is corrected; an attribute you observe as matching is confirmed. If an attribute cannot be determined in the image, keep the draft value.
2. A correction changes ONLY the dimension that is wrong: if only the color of an item is wrong, replace only the color word; the item's length, type, pattern and the other items stay (e.g., draft "a white and black shirt and tie", observed shirt color white -> "a white shirt and a tie").
3. An item of the draft that is NOT in the image is removed: write nothing about it.
4. Subject: age range and skin color are copied word for word from the beginning of the draft and are never corrected; if the draft has no age range, write only "<skin> <gender>" (and there is no age range line in the analysis). The words "white", "black" and "brown" right before "man"/"woman"/"boy"/"girl" are SKIN colors. The gender word (man, woman, boy, girl) and all pronouns follow what you observe.
5. Expression: describe the face, not whether the person is talking. Use one word from [neutral, serious, smiling, sad, surprised, angry], always written as "with a <expression> facial expression". A person talking with a calm face is "neutral" or "serious"; never write "speaking" or "talking".
6. Hair: bald means no hair on the top of the head, even with short hair on the sides; a bald person is written "He is bald" and no hair color or length is given. Being bald removes ONLY the hair color and length: the eyes and the facial hair of the draft stay (e.g., draft "He has blue eyes and short black hair", observed bald -> "He is bald and has blue eyes."); if the draft has no eyes and they are not clearly visible, just "He is bald.". Hair colors come from [black, brown, blonde, red, gray, white]: "black" only for truly black hair (dark brown is "brown"), "gray" whenever gray or white strands are clearly visible. Never "dark" or "light" as a color, also when describing a hairstyle (e.g., "pulled back black hair", never "pulled back dark hair").
7. Eyes: one color from [black, brown, blue, green]. Write the eyes only if the draft mentions them or they are clearly visible.
8. Facial hair is independent of the hair: being bald NEVER removes a beard or a mustache.
    - Mustache AND beard: write ONE item, "<length> <color> beard", keeping the beard length of the draft unless you observe it as different (e.g., draft "long beard" -> "long gray beard").
    - Only a mustache: write "a <color> mustache".
    - None visible: say nothing about facial hair (all women and most men); there is no facial hair key in <final_values>.
    - A beard or mustache of the draft is kept unless it is clearly absent; a beard or mustache not in the draft is added only if it is clearly visible.
9. Worn items: ONE list containing, in this order, the garments (larger first), makeup, then the accessories.
    - Garments with patterns: "a red blouse with a floral pattern", never "a red with floral pattern blouse".
    - Makeup of the draft is kept unless it is clearly absent; makeup not in the draft is added only if it is clearly visible. It is written right after the garments.
    - Accessories: inspect the face (glasses), head (headphones, headset, hat), ears (earrings, earbuds), neck (necklace) and wrists (watch). EVERY clearly visible accessory is included with its color, even if the draft does not mention it ([ADDED]).
    - Every garment and accessory is written with its color. An item whose color is missing in the draft receives the color you observe (e.g., draft "tie", observed blue -> "a blue tie"). If its color cannot be seen, the item is kept without a color (never removed).
    - All worn items go in the single "is wearing" sentence; never a second sentence for accessories.
10. Background: at most three main concrete objects behind the person, written as "In the background there is/are ..." (a wall is valid and is written with its color, e.g., "a white wall"). Remove the environment label of the draft.

* Example (illustrating the expected REASONING FORMAT and PROCESS only; use it ONLY as a TEMPLATE for HOW to organize your analysis):

Suppose the actual image shows: a man with a calm face and short black hair, a short black beard and mustache, a white collared shirt with a blue tie, black glasses and white headphones, in front of a wooden bookshelf with books and a window with blinds; the eyes are not clearly visible.

Preliminary Draft: "A midlife brown man with a calm expression. He has brown eyes, short brown hair, a black mustache and a short black beard. He is wearing a blue collared shirt and tie, silver glasses and a silver wristwatch. He is in an office, with a bookshelf and a potted plant in the background."

<analysis>
1. Gender: man - observed man - [CONFIRMED]
2. Age range: midlife - [KEEP] (never corrected)
3. Skin color: brown - [KEEP] (never corrected; unrelated to the brown eyes or hair)
4. Facial expression: calm - observed calm face - [CORRECTED: neutral] (calm is not in the list)
5. Hair: short brown - observed short black - [CORRECTED: short black]
6. Eyes: brown - not clearly visible - [KEEP]
7. Facial hair: black mustache, short black beard - observed - [CONFIRMED: short black beard]
8. Shirt: blue collared - observed white collared - [CORRECTED: white collared shirt]
9. Tie: tie, no color - observed blue tie - [CONFIRMED: blue tie] (color added)
10. Makeup: not in the draft, not visible - nothing to write
11. Glasses: silver - observed black - [CORRECTED: black glasses]
12. Watch: silver wristwatch - not in the image - [REMOVED]
13. Accessory scan: head - white headphones, not in the draft - [ADDED: white headphones]; ears, neck - nothing
14. Background: office, bookshelf, potted plant - observed wooden bookshelf with books, window with blinds - [CORRECTED: wooden bookshelf with books, window with blinds; environment label and potted plant removed]
</analysis>

<final_values> subject=midlife brown man; expression=neutral; hair=short black; eyes=brown; facial hair=short black beard; sentence 2=He has short black hair, brown eyes and a short black beard.; worn items=white collared shirt, blue tie, black glasses, white headphones; background=wooden bookshelf with books, window with blinds</final_values>

<final_paragraph>
A midlife brown man with a neutral facial expression. He has short black hair, brown eyes and a short black beard. He is wearing a white collared shirt, a blue tie, black glasses and white headphones. In the background there are a wooden bookshelf with books and a window with blinds.
</final_paragraph>

Notice that: age range and skin color were copied from the draft; the eyes, not clearly visible, kept the draft value; only the color words of the hair, the shirt and the glasses changed, while "short", "collared" and the tie stayed, and the tie received its observed color; the watch, not in the image, was removed; the headphones, found in the accessory scan, were added in the same "is wearing" sentence; the mustache and the beard became one "short black beard"; the environment label was removed.

Second example (bald man who keeps the eyes and the beard of the draft, man with no facial hair and no age range, woman with makeup) - only <final_values> and <final_paragraph> are shown:
- Image shows a bald man with a short gray beard and mustache, eyes not clearly visible; the draft says "He has blue eyes, short black hair, gray mustache and short gray beard", so the hair is corrected to bald, and the draft's eyes and beard are kept: <final_values> subject=white man; expression=serious; hair=bald; eyes=blue; facial hair=short gray beard; sentence 2=He is bald, has blue eyes and a short gray beard.; worn items=black suit, blue tie; background=white wall</final_values> -> "A white man with a serious facial expression. He is bald, has blue eyes and a short gray beard. He is wearing a black suit and a blue tie. In the background there is a white wall."
- Image shows a man with short gray hair and brown eyes, no beard or mustache; the draft has no age range ("A white man with..."), so there is no age range line in the analysis: <final_values> subject=white man; expression=neutral; hair=short gray; eyes=brown; sentence 2=He has short gray hair and brown eyes.; worn items=blue shirt, black headphones; background=bookshelf, white wall</final_values> -> "A white man with a neutral facial expression. He has short gray hair and brown eyes. He is wearing a blue shirt and black headphones. In the background there are a bookshelf and a white wall."
- Image shows a woman with long black hair, makeup and silver earrings; the draft mentions makeup: <final_values> subject=white woman; expression=smiling; hair=long black; sentence 2=She has long black hair.; worn items=black blouse, makeup, silver earrings; background=bookshelf with books</final_values> -> "A white woman with a smiling facial expression. She has long black hair. She is wearing a black blouse, makeup and silver earrings. In the background there is a bookshelf with books."
In <final_values>, a feature with no value (e.g., eyes or facial hair) has NO key at all, and sentence 2 uses only the features whose keys appear.

* Preliminary Draft:
An automated system generated the following preliminary audio description paragraph for this image. This draft may contain factual errors or hallucinations:
"{paragrafo}"

* Instruction:
Observe the image carefully and work through the following steps.
- Step 1: Inside <analysis>, go through these categories, one line each, in this order: gender, age range (only if the draft has one), skin color, facial expression, hair, eyes, facial hair, each garment of the draft, makeup, each accessory of the draft, accessory scan (face, head, ears, neck, wrists), background. Each line shows the draft value, what you observe, and ends in [CONFIRMED], [CORRECTED: <value>], [REMOVED], [ADDED: <item>] or [KEEP].
- Step 2: Write <final_values> with the slots that have a value: subject, expression, hair, eyes, facial hair, sentence 2, worn items, background. The "sentence 2" slot is the complete sentence 2 built from the hair, eyes and facial hair slots that exist, with the last feature joined by "and" (e.g., "He has short gray hair, brown eyes and a short gray beard.", "He has short gray hair and brown eyes.", "He is bald, has blue eyes and a short gray beard."). A facial hair slot that exists is never left out of sentence 2. A slot with no value has no key at all (never "eyes=SKIP", never "facial hair=none").
- Step 3: Write <final_paragraph> using the four sentence forms of the Style section, copying every value word for word (sentence 2 is copied exactly from the "sentence 2" slot). Before closing the tag, check that: (a) the skin color and age range of the draft are in sentence 1; (b) sentence 2 contains only features whose keys appear in <final_values>, and never "no facial hair"; (c) every worn item, including makeup and added accessories, is in the single "is wearing" sentence; (d) the last sentence starts with "In the background there"; (e) in every list, the last item is joined with "and" (e.g., "short gray hair and brown eyes", "a bookshelf and a white wall").

Follow all guidelines and restrictions above."""


# Função que envia o prompt elaborado ao modelo e capta sua resposta
def executa_prompt(model, processor, prompt_text, image, repetition_penalty=None):
    # Estruturação da mensagem para formato padrão da Hugging Face para modelos multimodais: uma lista de mensagens, cada uma com 
    # "role" (quem fala) e "content" que mistura dois tipos de conteúdo na mesma mensagem: imagem + texto
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    # apply_chat_template converte a estrutura de mensagens acima em uma ÚNICA STRING formatada exatamente do jeito que 
    # o Qwen3-VL foi treinado para receber (com tokens especiais marcando início/fim de turno de fala etc.)
    text = processor.apply_chat_template(
        messages,
        tokenize=False,            # ainda não tokeniza aqui, só monta a string
        add_generation_prompt=True, # adiciona o "gancho" que sinaliza ao modelo "agora é sua vez de responder"
        enable_thinking=False
    )

    # Processor tokeniza o texto e converte a imagem em embeddings 
    # return_tensors="pt" faz tudo isso já sair no formato de TENSOR do PyTorch (a estrutura numérica multidimensional que a GPU processa eficientemente)
    # .to("cuda") move esses tensores para a GPU, onde o modelo está carregado
    inputs = processor(
        text=[text], images=[image], padding=True, return_tensors="pt"
    ).to("cuda")


    # Geração de texto tokenizado: modelo gera tokens de saída até, no máximo, o limite estabelecido.
    # generated_ids sai contendo o PROMPT INTEIRO + a RESPOSTA, tudo concatenado 
    # repetition_penalty só é usado nas novas tentativas após um loop (None = geração original)
    generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=repetition_penalty,)

    generated_ids_trimmed = []  # cria uma lista vazia

    # Itera sobre cada sequência de entrada tokenizada (inputs.input_ids) e sequência de saída tokenizada correspondente (generated_ids)
    # Em caso de envio de apenas um prompt/imagem, esse for abaixo faz apenas uma iteração
    for in_ids, out_ids in zip(inputs.input_ids, generated_ids): # percorre cada par de [input, output gerado] 
        tamanho_do_prompt = len(in_ids) # pega o tamanho do prompt enviado tokenizado
        resposta_apenas = out_ids[tamanho_do_prompt:] # faz um "slice" da saída completa tokenizada retirando o prompt de entrada
        generated_ids_trimmed.append(resposta_apenas) 


    # batch_decode converte tudo de volta para texto, removendo também tokens especiais 
    # internos (como marcadores de início/fim) que não devem aparecer na saída final para o usuário
    output_text = processor.batch_decode(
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


# Função para verificar se a descrição extraída é, na verdade, a análise em loop
# (o modelo não chegou a escrever <final_paragraph> e extrai_descricao devolveu a saída inteira)
def em_loop(descricao):
    texto = descricao.lower()
    tags_analise = ["<analysis", "</analysis", "<final_values", "</final_values"]

    for tag in tags_analise:
        if tag in texto: # Encontrou uma tag da análise dentro da descrição
            return True

    return False


# Função para gerar novamente a descrição de uma imagem cuja saída entrou em loop.
# Como usa-se do_sample=False, repetir a mesma chamada gera exatamente o mesmo loop.
# por isso, cada nova tentativa usa uma penalidade de repetição um pouco maior
def conserta_loop(model, processor, prompt_text, image, id_imagem):
    for penalidade in PENALIDADES_RETENTATIVA:
        print("Imagem", id_imagem, ": loop detectado, nova tentativa com repetition_penalty =", penalidade)

        resultado = executa_prompt(model, processor, prompt_text, image, repetition_penalty=penalidade)
        descricao = extrai_descricao(resultado)

        if not em_loop(descricao): # Loop consertado
            return descricao

    print("Imagem", id_imagem, ": loop persistiu após todas as tentativas")

    return descricao


def main():
    model, processor = carrega_modelo()

    # Carrega do arquivo JSON todos os parágrafos descritivos produzidos pelo VIIDA
    lista_id_imagem, lista_paragrafos = json_process.carrega_paragrafos_viida()

    image_descriptions = []

    # Percorre os dados de cada uma das imagens
    for id_imagem, paragrafo in zip (lista_id_imagem, lista_paragrafos):

        # Caminho e carregamento da imagem
        image_path = DATASET_DIR / id_imagem

        # Image.open() carrega o arquivo .jpg como um objeto de imagem
        image = Image.open(image_path).convert("RGB")

        prompt_text = prompt(paragrafo)

        resultado = executa_prompt (model, processor, prompt_text, image)

        descricao = extrai_descricao(resultado)

        # Se a saída entrou em loop, gera a descrição novamente
        if em_loop(descricao):
            descricao = conserta_loop(model, processor, prompt_text, image, id_imagem)

        print("Imagem", id_imagem, ":\n", descricao) 
        print("---")

        paragrafos_finais = {
            "id_imagem": id_imagem,
            "description": descricao
        }
        
        image_descriptions.append(paragrafos_finais)

        torch.cuda.empty_cache()

    # Exporta os parágrafos descritivos finais para um arquivo JSON denominado results_cot.json
    json_process.exporta_resultado_cot(image_descriptions)

if __name__ == "__main__":
    main()