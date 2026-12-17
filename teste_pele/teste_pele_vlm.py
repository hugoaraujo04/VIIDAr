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

import torch
import json_process
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers import BitsAndBytesConfig

# Teste de viabilidade: pergunta a cor da pele à VLM usada nas técnicas (mesmo modelo, mesma quantização,
# decodificação gulosa) e grava a resposta exatamente como foi gerada.
# A comparação com o VIIDA e com as referências é feita em avalia_teste_pele.py.
# Não altera nenhum resultado das técnicas; só grava teste_pele/results_teste_pele_<modo>.json.

# Diretório do Dataset
DATASET_DIR = RAIZ / "webinar_dataset"
# ID do modelo no Hugging Face Hub (o mesmo do CoT, do Few-Shot e do estágio 2 do CoV)
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
# Modo do teste: "lista" (resposta restrita a white/black/brown, o vocabulário do VIIDA) ou "livre" (resposta aberta)
MODO = "livre"
# Máximo de tokens da resposta (uma palavra no modo lista; uma expressão curta no modo livre)
MAX_NEW_TOKENS = 20
# Arquivo de saída do teste (um por modo)
ARQUIVO_SAIDA = RAIZ / "teste_pele" / ("results_teste_pele_" + MODO + ".json")

PROMPTS = {
    "lista": """Look at the main person in this image. What is the person's skin color?
Answer with exactly one word from this list: white, black, brown.""",
    "livre": """Look at the main person in this image. What is the person's skin color?
Answer with a short expression.""",
}


# Função para carregar o modelo (mesma configuração das técnicas)
def carrega_modelo():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    return model, processor


# Função que envia a pergunta ao modelo e devolve a resposta em texto
def pergunta_pele(model, processor, image):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPTS[MODO]},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = processor(
        text=[text], images=[image], padding=True, return_tensors="pt"
    ).to("cuda")

    generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,)

    resposta_apenas = generated_ids[0][len(inputs.input_ids[0]):] # Retira o prompt da saída

    return processor.decode(resposta_apenas, skip_special_tokens=True).strip()


def main():
    model, processor = carrega_modelo()

    lista_id_imagem, _ = json_process.carrega_paragrafos_viida()

    resultados = []

    for id_imagem in lista_id_imagem:
        image = Image.open(DATASET_DIR / id_imagem).convert("RGB")

        resposta = pergunta_pele(model, processor, image)

        resultados.append({
            "id_imagem": id_imagem,
            "resposta_vlm": resposta,
        })

        print("Imagem", id_imagem, ":", resposta)

        torch.cuda.empty_cache()

    with open(ARQUIVO_SAIDA, 'w') as arquivo:
        json.dump(resultados, arquivo)


if __name__ == "__main__":
    main()
