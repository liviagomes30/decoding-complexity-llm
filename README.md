# Empirical Analysis of Complexity and Trade-offs in Decoding Strategies for Language Models

**Disciplina:** Análise e Projeto de Algoritmos — Unesp  
**Autora:** Lívia Gomes de Souza  
**Ano:** 2026

---

## Descrição

Este repositório contém o código, os dados e a análise estatística do trabalho empírico
"Análise Empírica de Complexidade e Trade-offs em Estratégias de Decodificação para
Modelos de Linguagem".

O trabalho avalia quatro estratégias de decodificação de texto para modelos de linguagem
autorregressivos utilizando o GPT-2 (124M parâmetros) como modelo de referência.
A execução foi restrita a CPU para isolar o custo algorítmico da etapa de decodificação,
sem o mascaramento introduzido pelo paralelismo de GPUs.

A contribuição central é a implementação e validação empírica de `MinPLogitsWarperLinear`,
uma variante do filtro Min-p (Nguyen et al., ICLR 2025) com complexidade O(|V|) por passo
de geração, em contraste com a implementação oficial do HuggingFace Transformers que opera
em O(|V| log |V|).

---

## Algoritmos Analisados

| Algoritmo                | Rótulo no CSV      | Complexidade por passo | Referência                                       |
| ------------------------ | ------------------ | ---------------------- | ------------------------------------------------ |
| Greedy Decoding          | `greedy`           | O(\|V\|)               | Linha de base determinística                     |
| Nucleus Sampling (Top-p) | `nucleus_sampling` | O(\|V\| log \|V\|)     | Holtzman et al. (ICLR 2020)                      |
| Min-p Sampling — oficial | `min_p_nlogn`      | O(\|V\| log \|V\|)     | Nguyen et al. (ICLR 2025); HuggingFace PR #30639 |
| Min-p Sampling — linear  | `min_p_linear`     | O(\|V\|)               | Contribuição deste trabalho                      |

---

## Principais Resultados

| Teste                                                | Estatística                                        | Valor                                                   |
| ---------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------- |
| Kruskal-Wallis (4 algoritmos, configs de referência) | H = 37,92; p = 2,93×10⁻⁸; ε² = 0,19                | Diferença significativa, efeito médio                   |
| Wilcoxon signed-rank (`min_p_nlogn` vs `min_p_linear`, pareado) | W = 203; p = 9,9×10⁻⁶; r = 0,625 | Efeito grande                                           |
| Speedup O(n log n) / O(n)                            | 1,084× (IC 95% BCa: [1,046×, 1,118×])              | Versão linear mais rápida em 78% das execuções pareadas |
| Spearman `min_p` × tempo                             | ρ = −0,049; IC 95% BCa [−0,182, +0,080]; p = 0,438 | Não significativo; IC inclui zero                       |
| Greedy — repetição de bigramas                       | 49,8%                                              | vs < 11% em qualquer algoritmo estocástico              |

---

## Estrutura do Repositório

```
.
├── README.md
├── LICENSE
├── CITATION.cff                             # Metadados de citação (padrão GitHub/Zenodo)
├── .gitignore
├── requirements.txt                         # Versões exatas para reprodutibilidade
│
├── src/                                     # Módulos Python auditáveis
│   ├── __init__.py
│   ├── min_p_linear.py                      # MinPLogitsWarper + MinPLogitsWarperLinear ← contribuição central
│   └── metrics.py                           # Funções de métricas (n-gramas, entropia, pool)
│
├── notebooks/                               # Versão modular do experimento
│   ├── 01_coleta_dados.ipynb                # Coleta das 1.550 execuções → gera o CSV
│   ├── 02_analise_estatistica.ipynb         # Testes estatísticos (KW, MW, Spearman, bootstrap)
│   └── 03_figuras.ipynb                     # Geração e salvamento das 9 figuras
│
├── analise_decodificacao_final.ipynb        # Notebook unificado original (referência completa)
│
├── data/
│   └── resultados_decodificacao_v4.csv      # Dataset com 1.550 execuções (577 KB)
│
└── results/
    ├── stats_summary.json                   # Resultados estatísticos em formato legível por máquina
    └── figures/
        ├── fig01_distribuicao_tempos.png
        ├── fig02_repeticao_ngramas.png
        ├── fig03_nucleus_entropia_tempo_topp.png
        ├── fig04_minp_tempo_entropia_pool.png
        ├── fig05_minp_tamanho_pool.png
        ├── fig06_minp_vs_topp_repeticao.png
        ├── fig07_tradeoff_tempo_qualidade.png
        ├── fig08_painel_sumario.png
        └── fig09_tokens_por_segundo.png
```

---

## Dataset

O arquivo `data/resultados_decodificacao_v4.csv` contém 1.550 linhas e 23 colunas.

**Composição:**

| Algoritmo          | Execuções                                            |
| ------------------ | ---------------------------------------------------- |
| `greedy`           | 50 (5 prompts × 10 runs × 1 configuração)            |
| `nucleus_sampling` | 500 (5 prompts × 10 runs × 5 top_p × 2 temperaturas) |
| `min_p_nlogn`      | 500 (5 prompts × 10 runs × 5 min_p × 2 temperaturas) |
| `min_p_linear`     | 500 (5 prompts × 10 runs × 5 min_p × 2 temperaturas) |
| **Total**          | **1.550**                                            |

**Colunas principais:**

| Coluna               | Tipo        | Descrição                                                                                |
| -------------------- | ----------- | ---------------------------------------------------------------------------------------- |
| `algoritmo`          | string      | Identificador do algoritmo (`greedy`, `nucleus_sampling`, `min_p_nlogn`, `min_p_linear`) |
| `top_p`              | float / NaN | Parâmetro do Nucleus Sampling (NaN para demais algoritmos)                               |
| `min_p`              | float / NaN | Parâmetro do Min-p Sampling (NaN para demais algoritmos)                                 |
| `temperatura`        | float       | Temperatura de escalonamento dos logits (0.7 ou 1.0)                                     |
| `prompt_idx`         | int         | Índice do prompt (0–4)                                                                   |
| `prompt`             | string      | Texto do prompt utilizado (redundante com `prompt_idx`, incluído para legibilidade)      |
| `run`                | int         | Índice da repetição (1–10)                                                               |
| `max_tokens`         | int         | Limite máximo de tokens gerados (constante = 50 em todo o experimento)                  |
| `tempo_execucao_s`   | float       | Tempo de execução da chamada `model.generate()` em segundos                              |
| `tps`                | float       | Tokens por segundo (`comprimento_tokens / tempo_execucao_s`)                             |
| `rep_bigrama`        | float       | Taxa de repetição de bigramas BPE [0, 1]                                                 |
| `rep_trigrama`       | float       | Taxa de repetição de trigramas BPE [0, 1]                                                |
| `rep_4grama`         | float       | Taxa de repetição de 4-gramas BPE [0, 1]                                                 |
| `rep_bigrama_words`  | float       | Taxa de repetição de bigramas sobre palavras (texto decoded, lowercase) [0, 1]           |
| `rep_trigrama_words` | float       | Taxa de repetição de trigramas sobre palavras [0, 1]                                     |
| `rep_4grama_words`   | float       | Taxa de repetição de 4-gramas sobre palavras [0, 1]                                      |
| `entropia_bits`      | float       | Entropia de Shannon média sobre todos os passos de geração (vocabulário completo)        |
| `pool_minp`          | float / NaN | Tamanho médio do pool Min-p ao longo de todos os passos                                  |
| `pool_nucleus`       | float / NaN | Tamanho médio do pool Nucleus ao longo de todos os passos                                |
| `comprimento_tokens` | int         | Número de tokens BPE gerados                                                             |
| `comprimento`        | int         | Número de palavras geradas (`len(texto.split())`)                                        |
| `chars_por_token`    | float       | Razão caracteres / palavras no texto gerado                                              |
| `texto_gerado`       | string      | Texto decodificado gerado pelo modelo                                                    |

**Parâmetros explorados:**

- `top_p` ∈ {0.5, 0.7, 0.9, 0.95, 1.0}
- `min_p` ∈ {0.01, 0.05, 0.1, 0.2, 0.5}
- `temperatura` ∈ {0.7, 1.0}
- `max_new_tokens` = 50 (fixo)

---

## Módulo Principal — `src/min_p_linear.py`

A contribuição central deste trabalho é isolada como módulo Python independente e importável:

```python
from src.min_p_linear import MinPLogitsWarper, MinPLogitsWarperLinear

# O(|V| log |V|) — implementação de referência (HuggingFace PR #30639)
warper_nlogn = MinPLogitsWarper(min_p=0.1)

# O(|V|) — contribuição deste trabalho
warper_linear = MinPLogitsWarperLinear(min_p=0.1)
```

Ambas as classes implementam a interface `__call__(input_ids, scores) -> scores` compatível
com `LogitsProcessorList` do HuggingFace Transformers.

---

## Como Reproduzir

### Opção A — Notebooks modulares (recomendado)

Execute os notebooks em `notebooks/` na ordem numérica:

| Notebook | Função | Tempo estimado |
|---|---|---|
| `01_coleta_dados.ipynb` | Gera o CSV com 1.550 execuções | ~30–70 min (CPU) |
| `02_analise_estatistica.ipynb` | Testes estatísticos completos | < 5 min |
| `03_figuras.ipynb` | Gera e salva as 9 figuras em `results/figures/` | < 2 min |

Para reproduzir **apenas a análise** a partir do CSV já existente, pule o notebook 01
e execute diretamente os notebooks 02 e 03.

### Opção B — Notebook unificado original

`analise_decodificacao_final.ipynb` contém todo o experimento em um único arquivo
(referência para auditoria completa).

### Opção C — Executar localmente

```bash
# 1. Clone o repositório
git clone https://github.com/liviagomes30/decoding-complexity-llm.git
cd decoding-complexity-llm

# 2. Crie um ambiente virtual (Python >= 3.9)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# 3. Instale as dependências (versões fixas)
pip install -r requirements.txt

# 4. Execute os notebooks modulares
jupyter notebook notebooks/
```

---

## Dependências

| Pacote | Versão testada |
|---|---|
| `transformers` | 4.44.2 |
| `torch` | 2.4.1 |
| `scipy` | 1.13.1 |
| `numpy` | 1.26.4 |
| `pandas` | 2.2.2 |
| `matplotlib` | 3.9.2 |
| `jupyter` | 1.1.1 |

Instalar com versões fixas: `pip install -r requirements.txt`

O experimento foi executado no Google Colaboratory (Python 3.10, CPU).
O modelo GPT-2 é baixado automaticamente pelo HuggingFace ao executar o notebook
(`~548 MB`, requer conexão com internet na primeira execução).

---

## Configuração do Experimento

| Parâmetro        | Valor                                       |
| ---------------- | ------------------------------------------- |
| Modelo           | GPT-2 base (`gpt2`)                         |
| Parâmetros       | 124M                                        |
| Vocabulário      | \|V\| = 50.257 tokens (BPE)                 |
| Hardware         | CPU (Google Colaboratory)                   |
| `max_new_tokens` | 50                                          |
| `N_RUNS`         | 10 repetições por configuração              |
| `RANDOM_SEED`    | 42                                          |
| Medição de tempo | `time.perf_counter()`                       |
| Warm-up          | Sim — 4 footprints cobertos antes da coleta |

---

## Referências

### Modelos de Linguagem e GPT-2

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language
models are unsupervised multitask learners. _OpenAI Blog_.

Hugging Face. (2023). GPT-2 Model Card. _Hugging Face Model Hub_.
https://huggingface.co/gpt2

Wolf, T. et al. (2020). Transformers: State-of-the-art natural language processing.
_Proceedings of EMNLP 2020 (System Demonstrations)_. Hugging Face.
https://arxiv.org/abs/1910.03771

Paszke, A. et al. (2019). PyTorch: An imperative style, high-performance deep learning
library. _Advances in Neural Information Processing Systems (NeurIPS 2019)_.
https://arxiv.org/abs/1912.01703

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., ... & Stoica, I. (2023).
Efficient memory management for large language model serving with PagedAttention.
_Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles (SOSP 2023)_.
https://arxiv.org/abs/2309.06180

### Estratégias de Decodificação

Fan, A., Lewis, M., & Dauphin, Y. (2018). Hierarchical neural story generation.
_Proceedings of ACL 2018_. https://arxiv.org/abs/1805.04833

Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). The curious case of neural
text degeneration. _International Conference on Learning Representations (ICLR 2020)_.
https://arxiv.org/abs/1904.09751

Welleck, J., Kulikov, I., Roller, S., Dinan, E., Cho, K., & Weston, J. (2019). Neural text
generation with unlikelihood training. _arXiv:1908.04635_.
https://arxiv.org/abs/1908.04635

Basu, S., Ramachandran, G. S., Keskar, N. S., & Varshney, L. R. (2021). Mirostat: A neural
text decoding algorithm that directly controls perplexity.
_International Conference on Learning Representations (ICLR 2021)_.
https://arxiv.org/abs/2007.14966

Nguyen, M. et al. (2025). Turning up the heat: Min-p sampling for creative and coherent
LLM outputs. _International Conference on Learning Representations (ICLR 2025)_.
https://arxiv.org/abs/2407.01082

### Survey

Shi, X. et al. (2024). A thorough examination of decoding methods in the era of LLMs.
_arXiv:2402.06925_. Survey que cataloga 13 algoritmos de decodificação e compara
desempenho em tarefas fechadas e abertas com Llama-2, MPT, CodeLlama e Qwen.
https://arxiv.org/abs/2402.06925

### Algoritmos e Complexidade

Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2009).
_Introduction to Algorithms_ (3rd ed.). MIT Press.

### Estatística

Cohen, J. (1988). _Statistical Power Analysis for the Behavioral Sciences_ (2nd ed.).
Lawrence Erlbaum Associates.

Rosenthal, R. (1991). _Meta-Analytic Procedures for Social Research_ (rev. ed.).
Sage Publications. [convenção r = Z/√N para tamanho de efeito do Wilcoxon]

Tomczak, M., & Tomczak, E. (2014). The need to report effect size estimates revisited.
_Trends in Sport Sciences_, 1(21), 19–25.

Wasserstein, R. L., & Lazar, N. A. (2016). The ASA statement on p-values: Context,
process, and purpose. _The American Statistician_, 70(2), 129–133.

Efron, B., & Tibshirani, R. J. (1993). _An Introduction to the Bootstrap_. Chapman & Hall.

---

## Citação

Se este trabalho for útil para sua pesquisa, por favor cite:

```bibtex
@misc{souza2026decoding,
  author       = {Souza, Lívia Gomes de},
  title        = {Empirical Analysis of Complexity and Trade-offs in Decoding
                  Strategies for Language Models},
  year         = {2026},
  institution  = {Universidade Estadual Paulista (Unesp)},
  note         = {Trabalho da disciplina Análise e Projeto de Algoritmos},
  url          = {https://github.com/liviagomes30/decoding-complexity-llm}
}
```

---

## Licença

Este repositório é disponibilizado sob a licença MIT. Ver arquivo `LICENSE`.
