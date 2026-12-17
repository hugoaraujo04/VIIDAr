# Medição de tempo de execução e de consumo de VRAM e de RAM do VIIDA e das técnicas (CoV, CoT e Few-Shot).
#
# Com MEDIR_DESEMPENHO = True, cada script mede o próprio desempenho e NÃO grava os seus resultados
# (results_*.json, image_questions.json, image_answers.json, paragraphs.json, dados_vqa.json continuam como estão). As medições vão para
# metricas/desempenho/<etapa>.json.
# Com MEDIR_DESEMPENHO = False, os scripts voltam a funcionar normalmente, gravando os resultados.
#
# Uso dentro de um script:
#   medicao.inicia("cot")         antes de carregar o modelo
#   medicao.fim_carregamento()    depois de carregar o modelo
#   medicao.finaliza()            no fim do script, no lugar da gravação dos resultados

import json
import resource
import time
from pathlib import Path

import torch

MEDIR_DESEMPENHO = False

RAIZ = Path(__file__).resolve().parent
PASTA_DESEMPENHO = RAIZ / "metricas" / "desempenho"
GB = 10 ** 9  # 1 GB = 1 bilhão de bytes

# Estado da medição em andamento
dados = {}


def agora():
    # Espera a GPU terminar o que estiver fazendo antes de ler o relógio, para que o tempo
    # medido inclua todo o processamento da GPU (as operações da GPU são assíncronas).
    torch.cuda.synchronize()
    return time.perf_counter()


def inicia(etapa):
    # Zera o registro de pico de memória e começa a contar o tempo de carregamento do modelo
    torch.cuda.reset_peak_memory_stats()
    dados["etapa"] = etapa
    dados["inicio_carregamento"] = agora()


def fim_carregamento():
    # Tempo para carregar o modelo e memória ocupada só pelo modelo carregado.
    # A partir daqui começa a contar o tempo de execução (sem o carregamento).
    dados["fim_carregamento"] = agora()
    dados["vram_modelo"] = torch.cuda.memory_allocated() / GB


# resultados_gravados: True quando o script também grava as descrições (ex.: qwen_isolado.py); só muda a mensagem final
def finaliza(resultados_gravados=False):
    fim = agora()
    tempo_carregamento = dados["fim_carregamento"] - dados["inicio_carregamento"]
    tempo_execucao = fim - dados["fim_carregamento"]

    resultado = {
        "etapa": dados["etapa"],
        "gpu": torch.cuda.get_device_name(0),
        "tempo_carregamento_modelo_s": tempo_carregamento,
        "tempo_total_sem_carregamento_s": tempo_execucao,  # processamento de todas as imagens
        "vram_gb": {
            # Memória ocupada pelos pesos do modelo, logo após o carregamento
            "modelo_carregado": dados["vram_modelo"],
            # Maior quantidade de memória usada pelos tensores do PyTorch durante a execução
            "pico_alocado": torch.cuda.max_memory_allocated() / GB,
            # Maior quantidade de memória reservada pelo PyTorch (inclui o cache do alocador);
            # é o valor mais próximo do que o nvidia-smi mostra, sem o contexto CUDA (~0,5 GB)
            "pico_reservado": torch.cuda.max_memory_reserved() / GB,
        },
        # Maior quantidade de RAM ocupada pelo processo desde o seu início, incluindo o carregamento
        # do modelo. No Linux, ru_maxrss é informado em kilobytes (1 KB = 1024 bytes).
        "ram_gb": {
            "pico": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB,
        },
    }

    PASTA_DESEMPENHO.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_DESEMPENHO / (dados["etapa"] + ".json")
    with open(caminho, "w") as arquivo:
        json.dump(resultado, arquivo, indent=2, ensure_ascii=False)

    print("\n=== Desempenho:", dados["etapa"])
    print("Tempo de carregamento do modelo: %.1f s" % tempo_carregamento)
    print("Tempo total sem o carregamento: %.1f s" % tempo_execucao)
    print("VRAM: modelo %.2f GB | pico alocado %.2f GB | pico reservado %.2f GB"
          % (resultado["vram_gb"]["modelo_carregado"], resultado["vram_gb"]["pico_alocado"],
             resultado["vram_gb"]["pico_reservado"]))
    print("RAM: pico %.2f GB" % resultado["ram_gb"]["pico"])
    if resultados_gravados:
        print("Medição salva em", caminho)
    else:
        print("Medição salva em", caminho, "(os resultados da técnica NÃO foram gravados)")
