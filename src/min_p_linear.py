"""
min_p_linear.py — Min-p Sampling warpers para modelos de linguagem autorregressivos.

Duas implementações comparadas em Souza (2026):

  MinPLogitsWarper       — O(|V| log |V|) por passo; reproduz o algoritmo Min-p
                           conforme integrado ao HuggingFace Transformers via PR #30639,
                           que é a implementação de referência associada à publicação
                           científica de Nguyen et al. (ICLR 2025).

  MinPLogitsWarperLinear — O(|V|) por passo; contribuição deste trabalho.

BASELINE UTILIZADO
------------------
O experimento foi conduzido com transformers==4.44.2 (cf. requirements.txt), versão que
contém a implementação argsort do PR #30639. A comparação é feita contra o algoritmo
publicado por Nguyen et al. (ICLR 2025) em sua forma canônica — não contra otimizações
de engenharia posteriores à publicação.

A equivalência funcional entre MinPLogitsWarper e MinPLogitsWarperLinear é verificada
empiricamente nas figuras de repetição de n-gramas (ver notebooks/03_figuras.ipynb).

Referências:
    Nguyen, M. et al. (2025). Turning up the heat: Min-p sampling for creative and
    coherent LLM outputs. ICLR 2025. https://arxiv.org/abs/2407.01082

    Integração HuggingFace Transformers: PR #30639
    https://github.com/huggingface/transformers/pull/30639
"""

import torch


class MinPLogitsWarper:
    """
    Min-p Sampling: mantém tokens com probabilidade >= min_p * p_max.

    Reproduz o algoritmo Min-p conforme descrito em Nguyen et al. (ICLR 2025) e
    integrado ao HuggingFace Transformers via PR #30639 (presente em
    transformers==4.44.2, versão utilizada neste experimento).

    Usa torch.argsort para garantir min_tokens_to_keep, o que impõe ordenação
    completa do vocabulário em cada passo de geração, mesmo quando apenas um token
    precisa ser preservado.

    Complexidade por passo de geração: O(|V| log |V|), dominada pelo torch.argsort.
    """

    def __init__(self, min_p: float, filter_value: float = -float("Inf"),
                 min_tokens_to_keep: int = 1):
        if not (0 <= min_p <= 1.0):
            raise ValueError(f"`min_p` deve estar em [0, 1], recebido: {min_p}")
        if not isinstance(min_tokens_to_keep, int) or min_tokens_to_keep < 1:
            raise ValueError(f"`min_tokens_to_keep` deve ser inteiro positivo, recebido: {min_tokens_to_keep}")
        self.min_p              = min_p
        self.filter_value       = filter_value
        self.min_tokens_to_keep = min_tokens_to_keep

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        probs = torch.softmax(scores, dim=-1)
        top_probs, _ = probs.max(dim=-1, keepdim=True)
        scaled_min_p = self.min_p * top_probs
        tokens_to_remove = probs < scaled_min_p
        # Ordena o vocabulário completo para localizar os min_tokens_to_keep mais prováveis.
        # Esta ordenação — O(|V| log |V|) — é o custo que MinPLogitsWarperLinear elimina.
        sorted_indices = torch.argsort(scores, descending=True, dim=-1)
        sorted_indices_to_remove = torch.gather(
            tokens_to_remove, dim=-1, index=sorted_indices
        )
        sorted_indices_to_remove[..., :self.min_tokens_to_keep] = False
        tokens_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        return scores.masked_fill(tokens_to_remove, self.filter_value)


class MinPLogitsWarperLinear:
    """
    Min-p Sampling em O(|V|) por passo: elimina torch.argsort substituindo-o por
    uma única chamada a probs.max(), que retorna simultaneamente o valor e o índice
    do token mais provável.

    Diferença estrutural em relação a MinPLogitsWarper (PR #30639):
      - MinPLogitsWarper  usa torch.argsort(scores) → ordena o vocabulário inteiro,
        O(|V| log |V|), para identificar quais tokens preservar.
      - MinPLogitsWarperLinear usa probs.max() → localiza o token mais provável em
        O(|V|), obtendo valor e índice em uma única varredura, e o preserva via
        scatter_ sem qualquer ordenação.

    Restrição: válida para min_tokens_to_keep=1, configuração padrão do experimento
    e caso de uso predominante em geração autorregressiva.

    A equivalência funcional com MinPLogitsWarper é verificada empiricamente nas
    figuras de repetição de n-gramas (notebooks/03_figuras.ipynb): as distribuições
    de qualidade são estatisticamente indistinguíveis entre as duas implementações.

    Complexidade por passo de geração: O(|V|).
    Contribuição: Souza (2026). Disciplina Análise e Projeto de Algoritmos — Unesp.
    """

    def __init__(self, min_p: float, filter_value: float = -float("Inf")):
        if not (0.0 <= min_p <= 1.0):
            raise ValueError(f"`min_p` deve estar em [0, 1], recebido: {min_p}")
        self.min_p        = min_p
        self.filter_value = filter_value

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        probs = torch.softmax(scores, dim=-1)
        # probs.max() retorna valor e índice do token mais provável em uma única
        # varredura sobre o vocabulário — substitui o argsort de MinPLogitsWarper.
        top_probs, top_idx = probs.max(dim=-1, keepdim=True)
        scaled_min_p = self.min_p * top_probs
        tokens_to_remove = probs < scaled_min_p
        # Preserva o token mais provável sem ordenação (min_tokens_to_keep=1).
        tokens_to_remove.scatter_(1, top_idx, False)
        return scores.masked_fill(tokens_to_remove, self.filter_value)
