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
import medicao  
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers import BitsAndBytesConfig

# Diretório do Dataset
DATASET_DIR = RAIZ / "webinar_dataset"
# ID do modelo no Hugging Face Hub (repositório online de modelos treinados)
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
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
Your task is to correct an automated audio description draft of a webinar image, using the actual image as ground truth.

* Style:
- LENGTH: approximately 125 to 280 characters. Use the present tense, neutral language, no opinions.
- The paragraph always has these sentences, in this order, with these exact forms:
    1. "A/An <age> <skin> <gender> with a <expression> facial expression."
    2. Physical features: "He/She has [present features]." Combine ONLY the available physical features (hair, eyes, facial hair) using commas and "and". 
       - Omit missing features entirely. Never mention a feature you do not have.
       - Correct examples: "He has brown eyes.", "She has long black hair and brown eyes.", "He has short black hair and a short black beard.", "He has short gray hair, brown eyes and a short gray beard."
       - If bald: "He is bald, has [present features]." (e.g., "He is bald, has blue eyes and a short white beard.", "He is bald and has black eyes.", or just "He is bald.").
       - The last feature is always joined by "and", also when there are only two features.
       - Hair is written as "<length> <color> hair" (e.g., "short gray hair", "long black hair").
    3. "He/She is wearing <garments>, <makeup>, <accessories>." (one single sentence; omit it only if there are no worn items).
    4. "In the background there is <object>/there are <objects>." (mandatory, always the last sentence). Use "there is" for one object and "there are" for two or more, with articles before each object (e.g., "In the background there are a bookshelf and a window with blinds.", "In the background there is a painting on the wall.").

* Restrictions:
- Never use "image of", "the photo shows" or environment labels (e.g., "office", "library", "conference room"); describe only concrete objects.
- Never use "no", "none", "without", "absent" or their variations (e.g., never "no beard"), and never placeholders such as "unspecified" or "unknown".
- NEVER invent colors (e.g., "white eyes") to fill a missing attribute. NEVER use phrases like "unspecified eyes", "no facial hair", or "unspecified facial hair". If a feature is absent or removed, act as if it does not exist. This applies especially to women: their drafts almost never mention facial hair, so a woman's sentence 2 never says anything about facial hair (e.g., "She has long black hair and brown eyes.").
- Never use uncertainty or speculation ("seems", "appears", "possibly", "perhaps"), and never "or" to present alternatives.
- Never transcribe text visible in the image and never describe the content of pictures, posters or screens.
- All worn items go in the single "is wearing" sentence. NEVER write a second sentence for accessories (never "He is wearing black glasses." after the clothing sentence).
- Sentence 2 contains ONLY hair, eyes and facial hair: glasses and other accessories never go in it (never "He has short gray hair and wears glasses.").
- Use "An" before a vowel sound ("An elderly white man").
- Write in English.

* Correction rules:
1. The image is the ground truth: correct what you observe as different and keep what matches. A correction changes only the wrong dimension (e.g., only the color word); the item's length, type and the other items stay. An item repeated in the draft is written only once.
2. Anything you cannot clearly check in the image is kept as in the draft. Only an item that is clearly NOT in the image is removed; not seeing an item clearly is never a reason to remove it.
3. Subject: age range and skin color are copied word for word from the draft and never corrected; if the draft has no age range, write only "<skin> <gender>". The words "white", "black" and "brown" right before "man"/"woman" are skin colors. The gender word and the pronouns follow the image.
4. Expression: describe the face with one word from [neutral, serious, smiling, sad, surprised, angry]; a person talking with a calm face is "neutral" or "serious"; never "speaking" or "talking".
5. Hair: bald means no hair on the top of the head. Being bald removes ONLY the hair color and length: the eyes and the facial hair of the draft stay. Hair colors come from [black, brown, blonde, red, gray, white] ("black" only for truly black hair; never "dark" or "light", also in hairstyles such as "pulled back black hair").
6. Eyes: one color from [black, brown, blue, green], never any other color. The draft's eyes are kept unless you clearly observe a different color; eyes not in the draft are added only if they are open and their color is clearly visible.
7. Facial hair is independent of the hair (being bald never removes a beard).
    - Mustache and beard: one item, "<length> <color> beard", keeping the draft beard length unless observed as different (e.g., draft "gray beard and long beard" -> "long gray beard").
    - Only a mustache: "a <color> mustache".
    - A beard or mustache of the draft is kept unless it is clearly absent; a beard or mustache not in the draft is added only if it is clearly visible; none at all (all women and most men): say nothing about facial hair.
8. Worn items: garments first (larger first), then makeup, then accessories, all in one sentence.
    - Every garment and accessory is written with its color; an item without a color in the draft receives the color you observe (e.g., draft "tie", observed blue -> "a blue tie"). If its color cannot be seen, the item is kept without a color (never removed).
    - Makeup of the draft is kept unless it is clearly absent; makeup not in the draft is added only if it is clearly visible.
9. Accessories: they are very common in webinars and often missing from the draft, so always look for them in the image.
    - Check each body part: the face (glasses), the head (headphones, headset, hat), the ears (earrings, earbuds), the neck (necklace) and the wrists (watch, bracelet).
    - EVERY clearly visible accessory is added with its color, even if the draft does not mention it (e.g., draft without accessories, observed black glasses and white earbuds -> "..., black glasses and white earbuds").
    - An accessory of the draft is kept, with its color corrected if needed, unless it is clearly absent; an accessory that is not visible is never invented.
    - Accessories are worn items: they go at the end of the "is wearing" sentence, never in sentence 2 (e.g., "He has short gray hair and brown eyes. He is wearing a blue shirt and black glasses.", never "He has short gray hair and wears black glasses.").
10. Background: at most three main concrete objects behind the person; remove the environment label of the draft; a wall is written with its color (e.g., "a white wall").

* Expected correction examples:
NOTE: The examples are illustrative only, with no associated real image; the line "Image shows" replaces the image. They are provided solely as a reference for structure and behavior: never copy their values.

Example 1 (colors corrected, color added to the tie, mustache and beard merged, removed watch, added accessory, environment label removed):
Draft: "A midlife brown man with a calm expression. He has brown eyes, short brown hair, a black mustache and a short black beard. He is wearing a blue collared shirt and tie, silver glasses and a silver wristwatch. He is in an office, with a bookshelf and a potted plant in the background."
Image shows: short black hair, calm face, eyes not clearly visible, short black beard and mustache, white collared shirt with a blue tie, black glasses, white headphones, no watch, a wooden bookshelf with books and a window with blinds.
Corrected: <final_paragraph>A midlife brown man with a neutral facial expression. He has short black hair, brown eyes and a short black beard. He is wearing a white collared shirt, a blue tie, black glasses and white headphones. In the background there are a wooden bookshelf with books and a window with blinds.</final_paragraph>

Example 2 (bald with beard and eyes kept, the person is talking):
Draft: "An elderly white man with surprise expression. He has blue eyes, gray mustache and gray short beard. He is bald. He is wearing a black shirt. He is in the living room, with pictures in the background."
Image shows: bald man talking with a calm face, blue eyes, short white beard and mustache, black shirt, no accessories, framed pictures on a beige wall.
Corrected: <final_paragraph>An elderly white man with a neutral facial expression. He is bald, has blue eyes and a short white beard. He is wearing a black shirt. In the background there are framed pictures on a beige wall.</final_paragraph>

Example 3 (woman with makeup, two physical features, accessory added):
Draft: "A white woman with surprised expression. She has brown eyes and long black hair. She is wearing a black blouse and makeup. She is in the library, with books in the background."
Image shows: smiling woman, long black hair, brown eyes, black blouse, makeup, silver earrings, a bookshelf with books.
Corrected: <final_paragraph>A white woman with a smiling facial expression. She has long black hair and brown eyes. She is wearing a black blouse, makeup and silver earrings. In the background there is a bookshelf with books.</final_paragraph>

Example 4 (bald, the eyes of the draft kept, gender corrected, no age range in the draft, glasses added):
Draft: "A black woman with serious expression. She has black eyes and short black hair. She is wearing a blue suit and blue tie. She is in the studio, with a wall in the background."
Image shows: bald man with a serious face, no beard, eyes not clearly visible, blue suit, white shirt, blue tie, black glasses, a gray wall.
Corrected: <final_paragraph>A black man with a serious facial expression. He is bald and has black eyes. He is wearing a blue suit, a white shirt, a blue tie and black glasses. In the background there is a gray wall.</final_paragraph>

Example 5 (man without facial hair, hair color corrected, accessory added):
Draft: "A white man with smile expression. He has brown eyes and short black hair. He is wearing a blue shirt. He is in the office, with a window in the background."
Image shows: smiling man, short brown hair, brown eyes, no beard or mustache, blue shirt, black headphones, a window with white curtains.
Corrected: <final_paragraph>A white man with a smiling facial expression. He has short brown hair and brown eyes. He is wearing a blue shirt and black headphones. In the background there is a window with white curtains.</final_paragraph>

Example 6 (mustache and beard merged into one beard, hair word order fixed, glasses kept and colored, eyes not visible and not in the draft):
Draft: "A midlife white man with serious expression. He has gray short hair, gray mustache and gray short beard. He is wearing a black suit and glasses. He is in the office, with a map in the background."
Image shows: serious man, short gray hair, short gray beard and mustache, eyes not clearly visible, black suit, white shirt, silver glasses, a map on a white wall.
Corrected: <final_paragraph>A midlife white man with a serious facial expression. He has short gray hair and a short gray beard. He is wearing a black suit, a white shirt and silver glasses. In the background there is a map on a white wall.</final_paragraph>

Notice that: the draft's facial hair is kept in examples 1, 2 and 6 (a mustache and a beard are always merged into one beard, never reduced to a mustache); in examples 3, 4 and 5 nobody has facial hair, so sentence 2 never mentions it; being bald keeps the eyes and the beard of the draft (examples 2 and 4); accessories not in the draft are added at the end of the "is wearing" sentence (examples 1, 3, 4 and 5), accessories of the draft are kept with their color (examples 1 and 6), and no accessory is invented when none is visible (example 2); sentence 2 never contains accessories; with two physical features, they are joined by "and" (examples 3, 5 and 6).

* Preliminary Draft:
An automated system generated the following preliminary audio description paragraph for this image. This draft may contain factual errors or hallucinations:
"{paragrafo}"

* Instruction:
Observe the image and correct the Preliminary Draft following the style, restrictions, correction rules and examples above. The examples only show HOW to correct: never copy their values or sentences (colors, hair, facial hair, garments, accessories, objects); every value must come from this draft and this image. Provide only the corrected paragraph inside <final_paragraph> tags."""


# Função que envia o prompt elaborado ao modelo e capta sua resposta
def executa_prompt(model, processor, prompt_text, image):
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
    # o Qwen3VL foi treinado para receber (com tokens especiais marcando início/fim de turno de fala etc.)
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
    generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,)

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

# Função para extrair somente a descrição final feita pela VLM em relação à todo o conteúdo da saída
def extrai_descricao(texto):
    inicio_tag = "<final_paragraph>"
    fim_tag = "</final_paragraph>"

    # find retorna a posição onde a string começa no texto, (se não achar, retorna -1)
    inicio = texto.lower().find(inicio_tag.lower()) 

    if inicio != -1: # Se encontrou a tag de abertura
        inicio += len(inicio_tag) # Posição após o fim da tag de abertura, onde começa o parágrafo

        fim = texto.lower().find(fim_tag.lower(), inicio) # O segundo parâmetro indica de onde começar a procurar a tag de fim

        if fim != -1: # Se achou a tag de fim
            return texto[inicio:fim].strip() # "Fatia" o texto para pegar o conteúdo entre as tags

        # Tag de abertura encontrada, mas sem fechamento
        return texto[inicio:].strip()

    return texto.strip() # Se não encontrou as tags, retorna tudo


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

        print("Imagem", id_imagem, ":\n", descricao) 
        print("---")

        paragrafos_finais = {
            "id_imagem": id_imagem,
            "description": descricao
        }
                
        image_descriptions.append(paragrafos_finais)
        
        torch.cuda.empty_cache()

    # Exporta os parágrafos descritivos finais para um arquivo JSON denominado results_few_shot.json
    json_process.exporta_resultado_few_shot(image_descriptions)

if __name__ == "__main__":
    main()        