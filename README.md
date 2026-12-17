# VIIDAr: refinamento de descrições visuais inclusivas de cenas de webinários

Código e resultados do Trabalho de Conclusão de Curso *Enriquecendo descrições visuais inclusivas de webinários: uma abordagem baseada em Pequenos Modelos de Linguagem e Engenharia de Prompts* (Universidade Federal de Viçosa).

Os métodos VIIDAr refinam as descrições produzidas pelo VIIDA (Fernandes et al., 2024), um *pipeline* que descreve cenas de webinários para pessoas cegas ou com baixa visão. O refinamento usa o SLM [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), o VLM [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) e técnicas de Engenharia de Prompt:

| Método | Técnica | Modelos |
|---|---|---|
| VIIDAr-FS | *Few-Shot Prompting* | Qwen3-VL-8B-Instruct |
| VIIDAr-CoT | *Chain-of-Thought* | Qwen3-VL-8B-Instruct |
| VIIDAr-CoV | *Chain-of-Verification* adaptada, em três etapas | Qwen3-8B (etapas 1 e 3) e Qwen3-VL-8B-Instruct (etapa 2) |
| VIIDAr-CoV-P | VIIDAr-CoV + pós-processamento determinístico | Os mesmos da VIIDAr-CoV |

Os competidores Qwen-G (instrução genérica) e Qwen-DV (instrução que menciona pessoas com deficiência visual) usam o Qwen3-VL-8B-Instruct diretamente sobre a imagem, sem as informações do VIIDA.

## Conteúdo

```
├── run_models.py              # executa os métodos e os competidores
├── json_process.py            # leitura e gravação dos arquivos de entrada e saída
├── medicao.py                 # medição de tempo, VRAM e RAM
├── paragraphs.json            # descrições do VIIDA (entrada do FS, do CoT e da etapa 3 da CoV)
├── dados_vqa.json             # sentenças de VQA do VIIDA (entrada da etapa 1 da CoV)
├── few_shot/                  # VIIDAr-FS: script (com o prompt) e descrições geradas
├── cot/                       # VIIDAr-CoT: script (com o prompt) e descrições geradas
├── cov/                       # VIIDAr-CoV e VIIDAr-CoV-P: scripts das três etapas, pós-processamento,
│                              #   perguntas e respostas de verificação e descrições geradas
├── qwen_isolado/              # competidores Qwen-DV (qwen_isolado) e Qwen-G (qwen_isolado_generico)
├── teste_pele/                # teste complementar de identificação da cor da pele
└── metricas/
    ├── cider/, spice/, fleur/, vqascore/, invide/
    │   ├── resultados_<métrica>.json         # resultados agregados
    │   └── resultados_especificos/<método>.json  # pontuação de cada imagem
    ├── desempenho/                            # tempo de execução e consumo de VRAM e RAM
    └── testes_estatisticos_friedman_nemenyi/  # teste de Friedman + pós-teste de Nemenyi
```

Os *prompts* completos estão nos próprios *scripts* de cada método.

### Correspondência entre os nomes dos arquivos e os métodos

| Arquivo | Método |
|---|---|
| `viida` | VIIDA |
| `few_shot` | VIIDAr-FS |
| `cot` | VIIDAr-CoT |
| `cov_sem_pos` / `results_cov.json` | VIIDAr-CoV |
| `cov_com_pos` / `results_cov_pos.json` | VIIDAr-CoV-P |
| `qwen_isolado` | Qwen-DV |
| `qwen_generico` / `qwen_isolado_generico` | Qwen-G |

## O que não está incluído

- **Conjunto de dados.** As imagens e as descrições de referência pertencem ao conjunto de dados de Ferreira et al. (2023) e não são redistribuídas aqui. Para executar os métodos, coloque as 684 imagens na pasta `webinar_dataset/`, na raiz do repositório, com os nomes usados nos arquivos JSON (por exemplo, `-12fQAtzVVc#126600.jpg`).
- **VIIDA e InViDe.** O código do *pipeline* VIIDA e da métrica InViDe é de Fernandes et al. (2024) e não está aqui. As saídas do VIIDA usadas como entrada pelos métodos (`paragraphs.json` e `dados_vqa.json`) estão incluídas, então não é preciso executá-lo.
- **Cálculo das métricas.** Para CIDEr, SPICE, FLEUR, RefFLEUR, VQAScore e InViDe, estão incluídas as pontuações por imagem e os resultados agregados, mas não o código que as calculou.

## Requisitos

- Python 3.12 e as bibliotecas do `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como executar

1. Coloque as imagens em `webinar_dataset/` (veja acima).
2. Em `run_models.py`, marque como `True` o método a executar (`RODAR_FEW_SHOT`, `RODAR_COT`, `RODAR_COV` ou `RODAR_QWEN_ISOLADO`) e os demais como `False`.
3. Execute, a partir da raiz do repositório:

```bash
python run_models.py
```

A VIIDAr-CoV executa as três etapas em sequência. Para obter a VIIDAr-CoV-P, rode o pós-processamento depois da CoV:

```bash
python cov/pos_processamento_cov.py
```

As descrições são gravadas em `few_shot/results_few_shot.json`, `cot/results_cot.json`, `cov/results_cov.json`, `cov/results_cov_pos.json` e `qwen_isolado/results_qwen_isolado*.json`, substituindo as que acompanham o repositório.

Todos os modelos usam decodificação gulosa (`do_sample=False`), e o modo de raciocínio do Qwen3-8B fica desativado. Mesmo assim, versões diferentes de bibliotecas, de *drivers* ou de *hardware* podem produzir pequenas diferenças nas descrições.

## Medição de desempenho

Em `medicao.py`, altere `MEDIR_DESEMPENHO` para `True`. Nesse modo, cada *script* registra o tempo de execução e os picos de VRAM e RAM em `metricas/desempenho/<etapa>.json` e **não** grava as descrições. Os valores dos experimentos já estão nessa pasta.

## Teste complementar da cor da pele

- `teste_pele/teste_pele_vlm.py` pergunta ao Qwen3-VL-8B-Instruct a cor da pele da pessoa em cada imagem, com lista de opções (`MODO = "lista"`) ou resposta livre (`MODO = "livre"`). Requer as imagens do conjunto de dados.
- `teste_pele/avalia_teste_pele.py` compara as respostas com as descrições de referência. Requer o arquivo `referencias_formatado.json`, com as referências do conjunto de dados, que não está incluído.


## Testes estatísticos

O teste de Friedman, seguido do pós-teste de Nemenyi, compara os sete métodos em cada métrica, em cada categoria da SPICE e em cada critério da InViDe. Os resultados (p-valores, gráficos, postos médios e medianas) já estão na pasta. Para gerá-los novamente, use um ambiente próprio:


## Referências

- FERNANDES, D. L. et al. VIIDA and InViDe: computational approaches for generating and evaluating inclusive image paragraphs for the visually impaired. *Disability and Rehabilitation: Assistive Technology*, v. 20, n. 5, p. 1470–1495, 2024. DOI: [10.1080/17483107.2024.2437567](https://doi.org/10.1080/17483107.2024.2437567).
- FERREIRA, L. et al. Presenter-centric image collection and annotation: enhancing accessibility for the visually impaired. In: *2023 36th SIBGRAPI Conference on Graphics, Patterns and Images (SIBGRAPI)*. IEEE, 2023. p. 199–204.
