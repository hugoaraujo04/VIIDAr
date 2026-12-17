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
#MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
MAX_NEW_TOKENS = 256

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
def prompt (questoes):
    return f"""* Persona: You are an expert in objective visual verification.
Your task is to analyze the provided image and accurately answer a list of verification questions about it.

* Warning:
The questions you will answer were generated based on a preliminary, automated text draft, which may contain hallucinations, outdated information, or factual errors.
Therefore, some questions may rest on a false premise, assuming the existence of an attribute, object, or characteristic that is NOT actually present in the image (e.g., asking "What is the person's hair color?" when the person is bald, or "What color are the glasses?" when the person is not wearing glasses).

* Guidelines for answering:
1. Base your answers ONLY on what is explicitly visible in the provided image.
2. For EVERY question, first check whether the object, attribute, or characteristic it assumes is actually present in the image:
    - If it IS present, answer the question directly and factually.
    - If it is NOT present with no positive fact to report: answer exactly "Absent." Do not write a sentence.
    - If it is NOT present, but a positive condition replaces it: state that condition as a positive fact, never "Absent" and never a negation (e.g., asked about hair color and person is bald, answer "Bald."; asked about hair length and person is bald, answer "Bald.").
    - If it is impossible to determine: answer exactly "Not verifiable." Never write "not visible", "cannot be determined", "unclear" or similar.
    This applies to any attribute type, not only the examples above.
3. Provide short, objective, and factual answers. Never interpret.
    - Do not use interpretive or speculative language such as "suggesting", "appearing", "seems", "looks like", "indicating", "as if", "possibly" or "perhaps".
    - Never use "or" to present alternative interpretations.
4. Never transcribe visible text.
5. For questions like "What is the color of the person's eyes?", never answer "Absent." or "Not verifiable."
    - If it is difficult to determine the exact shade, you MUST still provide the closest match from the following list: [black, brown, blue, green].
6. Hair on the head (applies to EVERY question about the hair: color, length, type, or "Does the person have hair, or are they bald?"):
    - Bald means having no hair on the top of the head, even if there is short hair on the sides.
    - If the person is bald, answer exactly "Bald." to every hair question. NEVER answer "Absent." to a question about the hair: a missing hair is always "Bald.".
    - If the head is covered (hat, cap, scarf, turban, hood) and the hair cannot be seen, answer "Not verifiable.".
7. For questions like "Does the person have hair, or are they bald?":
    - If the person is bald, answer "Bald.".
    - If the person has hair, answer "Has <length> <color> hair." (e.g., "Has short gray hair.").
8. For the question "What main objects are behind the person?", answer in exactly one fluent sentence, mentioning the main objects (at most three).
    - Always start the sentence with "Behind the person, there is" or "Behind the person, there are" (e.g., "Behind the person, there are a wooden bookshelf with books and a window.").
    - Never answer "Absent." or "none" to this question: there is always something behind the person, at least a wall or a plain backdrop with its color.
    - Use only the word "behind" to indicate position and use it once.
    - Group the objects naturally within the same sentence.
    - Never use "or" to present alternative interpretations about the identity of an object; be specific.
    - Never transcribe any text visible in the scene, including names, captions, logos, brands, signs, banners, or screen content.
    - Do not describe the contents of pictures, posters, or screens.
    - If there are no objects and only a plain wall, mention it and include its color (e.g., red wall, blue wall, etc.).
9. For questions about the color of hair, mustache or beard, consider the following criteria:
    - Answer with exactly one color from this list: [black, brown, blonde, red, gray, white].
    - Classify the hair as "gray" whenever gray and white strands are clearly visible, even when mixed with each other or with dark hair.
    - Answer "black" only when the hair is truly black. Dark brown hair, or hair that looks brown under the light, is "brown".
    - Never answer "dark" or "light", alone or as a qualifier (e.g., never "dark brown"); choose the closest color from the list.
10. For the question "What accessories is the person wearing?", list only those that are clearly visible, along with their respective colors.
    - Some examples of accessories are glasses, headphones, necklaces, earrings, watches, etc.
    - Mention their respective colors (e.g., silver glasses, black headphones, etc.).
    - If the person is not wearing any accessories, answer "none".
    - The list must be consistent with your previous answers: every accessory whose color you gave in an earlier answer (e.g., glasses, headphones, necklace) MUST also be listed here.
11. For questions that only ask whether something is present (e.g., "Is the person wearing makeup?", "Is the person wearing a tie?"), answer exactly "Yes." or "Absent.".
12. For the question about facial expression, describe the face, not whether the person is talking. Answer with exactly one word from this list: [neutral, serious, smiling, sad, surprised, angry].
    - A person who is talking with an otherwise calm face is "neutral" or "serious". Never answer "speaking" or "talking".
13. For the question "Is the person a man, a woman, a boy or a girl?", always answer exactly one of: "Man.", "Woman.", "Boy.", "Girl.". Never answer "Absent." or "Not verifiable.".
14. For questions about the color of a garment or accessory, answer only with the color (and pattern, if any), e.g., "Blue.", "Black and white striped.".
15. Each answer must answer ONLY its own question. Never place the description of the background, or the answer of another question, under a different number, and never repeat an answer under two numbers.
16. Answer every question; never skip a question number.

* Output format:
- Return ONLY a numbered list of answers, using the exact same numbers as the corresponding questions.
- Each line must follow exactly this format: "<number>. <answer>"
- Do not include any additional text.

* Questions to answer:
{questoes}

* Instruction:
Carefully observe the image and answer ALL questions listed above, following the guidelines and output format exactly."""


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


def main():
    model, processor = carrega_modelo()

    # Carrega do arquivo JSON todas as questões elaboradas pela LLM na etapa 1 do COV
    lista_id_imagem, lista_questoes = json_process.carrega_questoes_imagem()

    image_answers = []

    # Percorre os dados de cada uma das imagens
    for id_imagem, questoes in zip (lista_id_imagem, lista_questoes):

        # Caminho e carregamento da imagem
        image_path = DATASET_DIR / id_imagem

        # Image.open() carrega o arquivo .jpg como um objeto de imagem
        image = Image.open(image_path).convert("RGB")

        prompt_text = prompt(questoes)

        # Respostas para as perguntas geradas pelo modelo
        resultado = executa_prompt (model, processor, prompt_text, image)

        print("Imagem", id_imagem, ":\n", resultado) 
        print("---")

        dados_image_answer = {
            "id_imagem":id_imagem,
            "answers": resultado
        }

        image_answers.append(dados_image_answer)

        torch.cuda.empty_cache()

    # Exporta as respostas para as perguntas para um arquivo JSON denominado image_answers
    json_process.exporta_respostas_imagem(image_answers)

if __name__ == "__main__":
    main()