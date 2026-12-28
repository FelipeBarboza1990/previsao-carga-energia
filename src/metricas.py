"""Métricas de erro da previsão."""

import numpy as np
import pandas as pd


def _como_arrays(real, previsto) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(real, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    if real.shape != previsto.shape:
        raise ValueError(f"Tamanhos diferentes: real {real.shape}, previsto {previsto.shape}")
    if real.size == 0:
        raise ValueError("Sem valores para comparar")
    if np.isnan(real).any() or np.isnan(previsto).any():
        raise ValueError("Há valores vazios (NaN) no real ou no previsto")
    return real, previsto


def mae(real, previsto) -> float:
    """Erro absoluto médio, na mesma unidade da série (MW médio)."""
    real, previsto = _como_arrays(real, previsto)
    return float(np.mean(np.abs(real - previsto)))


def mape(real, previsto) -> float:
    """Erro percentual absoluto médio, em %. Não aceita valor real igual a zero."""
    real, previsto = _como_arrays(real, previsto)
    if (real == 0).any():
        raise ValueError("MAPE indefinido: há valor real igual a zero")
    return float(np.mean(np.abs((real - previsto) / real)) * 100)


def cobertura(real, inferior, superior) -> float:
    """Percentual de dias em que o valor real ficou dentro do intervalo [inferior, superior]."""
    real = np.asarray(real, dtype=float)
    dentro = (real >= np.asarray(inferior, dtype=float)) & (real <= np.asarray(superior, dtype=float))
    return float(np.mean(dentro) * 100)


def resumo(grupo: pd.DataFrame) -> pd.Series:
    """MAE, MAPE e (se houver intervalo) cobertura de um conjunto de previsões."""
    resultado = {
        "mae_mwmed": mae(grupo["real"], grupo["previsao"]),
        "mape_pct": mape(grupo["real"], grupo["previsao"]),
        "dias": len(grupo),
    }
    if grupo["inferior"].notna().all():
        resultado["cobertura_80_pct"] = cobertura(grupo["real"], grupo["inferior"], grupo["superior"])
    else:
        resultado["cobertura_80_pct"] = np.nan
    return pd.Series(resultado)
