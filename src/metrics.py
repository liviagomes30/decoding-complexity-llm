"""
metrics.py — Funções de métricas de qualidade e diversidade para texto gerado.

Usadas durante a coleta de dados (notebooks/01_coleta_dados.ipynb) para
preencher as colunas do dataset resultados_decodificacao_v4.csv.

Métricas computadas por execução:
  - Repetição de n-gramas BPE (bigrama, trigrama, 4-grama) — IDs de tokens
  - Repetição de n-gramas em palavras (bigrama, trigrama, 4-grama) — texto decoded
  - Comprimento em palavras e razão chars/palavra
  - Entropia de Shannon média sobre todos os passos de geração
  - Tamanho médio do pool Min-p e Nucleus ao longo dos passos
"""

import numpy as np
import torch


def calcular_repeticao_ngramas_words(texto: str, n: int) -> float:
    """Fração de n-gramas repetidos sobre palavras (texto decoded, lowercase split).

    Retorna 0.0 se o texto tem menos palavras do que n.
    """
    palavras = texto.lower().split()
    if len(palavras) < n:
        return 0.0
    ngrams = [tuple(palavras[i:i + n]) for i in range(len(palavras) - n + 1)]
    total  = len(ngrams)
    unique = len(set(ngrams))
    return round(1.0 - unique / total, 4) if total > 0 else 0.0


def calcular_repeticao_ngramas_tokens(token_ids: torch.Tensor, n: int) -> float:
    """Fração de n-gramas repetidos sobre IDs de tokens BPE.

    Retorna 0.0 se não há n-gramas suficientes para calcular.
    """
    ids = token_ids.tolist()
    if len(ids) < n:
        return 0.0
    ngrams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    total  = len(ngrams)
    unique = len(set(ngrams))
    return 1.0 - unique / total if total > 0 else 0.0


def _entropia_passo(logits_passo: torch.Tensor) -> float:
    """Entropia de Shannon (bits) sobre o vocabulário completo em um único passo.

    Usa o vocabulário completo (|V| = 50.257 tokens para GPT-2), sem filtro prévio,
    para refletir a distribuição real de probabilidade antes de qualquer warper.
    """
    probs = torch.softmax(logits_passo, dim=-1)
    h = -torch.sum(probs * torch.log2(probs + 1e-10))
    return max(0.0, h.item())


def calcular_tamanho_nucleo_minp_passo(logits: torch.Tensor, min_p: float) -> int:
    """Número de tokens no pool Min-p em um único passo."""
    probs    = torch.softmax(logits, dim=-1)
    p_max    = probs.max().item()
    p_scaled = min_p * p_max
    return int((probs >= p_scaled).sum().item())


def calcular_tamanho_nucleo_topp_passo(logits: torch.Tensor, top_p: float) -> int:
    """Número de tokens no pool Top-p (Nucleus) em um único passo."""
    if top_p >= 1.0:
        return logits.shape[-1]
    probs = torch.softmax(logits, dim=-1)
    probs_sorted, _ = torch.sort(probs, descending=True)
    cumsum    = torch.cumsum(probs_sorted, dim=-1)
    pool_size = int((cumsum < top_p).sum().item()) + 1
    return min(pool_size, logits.shape[-1])


def calcular_todas_metricas(texto_gerado: str,
                            all_scores: tuple = None,
                            min_p: float = None,
                            top_p: float = None,
                            tokens_gerados: torch.Tensor = None) -> dict:
    """Agrega todas as métricas em um dicionário compatível com o CSV."""
    n_tokens = int(tokens_gerados.shape[0]) if tokens_gerados is not None else None

    metricas = {
        "rep_bigrama":        calcular_repeticao_ngramas_tokens(tokens_gerados, 2) if tokens_gerados is not None else None,
        "rep_trigrama":       calcular_repeticao_ngramas_tokens(tokens_gerados, 3) if tokens_gerados is not None else None,
        "rep_4grama":         calcular_repeticao_ngramas_tokens(tokens_gerados, 4) if tokens_gerados is not None else None,
        "rep_bigrama_words":  calcular_repeticao_ngramas_words(texto_gerado, 2),
        "rep_trigrama_words": calcular_repeticao_ngramas_words(texto_gerado, 3),
        "rep_4grama_words":   calcular_repeticao_ngramas_words(texto_gerado, 4),
        "comprimento":        len(texto_gerado.split()),
        "comprimento_tokens": n_tokens,
        "chars_por_token":    round(len(texto_gerado) / max(len(texto_gerado.split()), 1), 2),
        "texto_gerado":       texto_gerado,
        "entropia_bits":      None,
        "pool_minp":          None,
        "pool_nucleus":       None,
    }

    if all_scores is not None:
        entropias = [_entropia_passo(s[0]) for s in all_scores]
        metricas["entropia_bits"] = float(np.mean(entropias)) if entropias else None

        if min_p is not None:
            pools = [calcular_tamanho_nucleo_minp_passo(s[0], min_p) for s in all_scores]
            metricas["pool_minp"] = float(np.mean(pools)) if pools else None
        elif top_p is not None:
            pools = [calcular_tamanho_nucleo_topp_passo(s[0], top_p) for s in all_scores]
            metricas["pool_nucleus"] = float(np.mean(pools)) if pools else None

    return metricas
