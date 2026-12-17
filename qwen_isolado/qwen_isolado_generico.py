import os
import sys
from pathlib import Path

# __file__ = caminho deste script
# .resolve(), caminho absoluto
# .parent, pasta do script (qwen_isolado)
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


# Função com prompt utilizado (o mesmo para todas as imagens)
# Segunda abordagem de comparação: instrução menos direcionada, sem mencionar o público (pessoas com deficiência visual).
# A primeira abordagem (qwen_isolado.py) usa "Describe this image for visually impaired people in a single paragraph."
def prompt():
    return """Describe this image in a single paragraph."""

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

def main():
    medicao.inicia("qwen_isolado_generico") # Começa a medir antes de carregar o modelo

    model, processor = carrega_modelo()

    medicao.fim_carregamento() # A partir daqui, mede o tempo de processamento das imagens

    # Usa a lista de imagens do VIIDA para manter as mesmas 684 imagens, na mesma ordem das demais técnicas
    # (o parágrafo do VIIDA não é usado aqui)
    lista_id_imagem, _ = json_process.carrega_paragrafos_viida()

    image_descriptions = []

    # Percorre cada uma das imagens
    for id_imagem in lista_id_imagem:

        # Caminho e carregamento da imagem
        image_path = DATASET_DIR / id_imagem

        # Image.open() carrega o arquivo .jpg como um objeto de imagem
        image = Image.open(image_path).convert("RGB")

        prompt_text = prompt()

        resultado = executa_prompt (model, processor, prompt_text, image)

        # A resposta inteira é a descrição (não há tags como <final_paragraph> para extrair)
        descricao = resultado.strip()

        print("Imagem", id_imagem, ":\n", descricao)
        print("---")

        paragrafos_finais = {
            "id_imagem": id_imagem,
            "description": descricao
        }

        image_descriptions.append(paragrafos_finais)

        torch.cuda.empty_cache()

    # Diferente das demais técnicas, este script mede E grava as descrições na mesma execução
    # (independente de MEDIR_DESEMPENHO), pois não há resultado anterior a preservar.
    # A medição é finalizada antes da gravação, para que a escrita do JSON não entre no tempo medido.
    # Grava a medição em metricas/desempenho/qwen_isolado_generico.json
    medicao.finaliza(resultados_gravados=True)

    # Exporta as descrições para um arquivo JSON denominado results_qwen_isolado_generico.json, na pasta deste script
    json_process.exporta_resultado_qwen_isolado_generico(image_descriptions)

if __name__ == "__main__":
    main()
