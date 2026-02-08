"""
Exemplo de Uso do Kelly Optimizer
==================================

Este script demonstra como usar a classe KellyOptimizer para
otimizar um portfólio com 3 ativos.
"""

import sys
sys.path.append('../src')

import numpy as np
from kelly_optimizer import KellyOptimizer


def exemplo_basico():
    """Exemplo básico com 3 ativos."""
    
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║  EXEMPLO 1: Portfólio com 3 Ativos                            ║")
    print("╚════════════════════════════════════════════════════════════════╝\n")
    
    # Definir retornos esperados (forma natural)
    retornos_esperados = np.array([0.08, 0.12, 0.06])  # 8%, 12%, 6%
    
    # Matriz causal: Ativo 2 → Ativo 1 (20%), Ativo 3 → Ativo 1 (10%)
    #                Ativo 3 → Ativo 2 (15%)
    B = np.array([
        [0.0, 0.2, 0.1],   # Ativo 1 recebe influência de 2 e 3
        [0.0, 0.0, 0.15],  # Ativo 2 recebe influência de 3
        [0.0, 0.0, 0.0]    # Ativo 3 é independente
    ])
    
    # Volatilidades dos choques idiossincráticos
    volatilidades = np.array([0.20, 0.25, 0.22])  # 20%, 25%, 22%
    S = np.diag(volatilidades ** 2)
    
    # Taxa livre de risco: 3% a.a.
    R = 1.03
    
    # Nomes dos ativos
    nomes = ["Ações Tech", "Bonds Corporativos", "Commodities"]
    
    # Criar otimizador
    optimizer = KellyOptimizer(
        mu=retornos_esperados,
        B=B,
        S=S,
        R=R,
        n_samples=10**6,
        usar_jax=True,
        permitir_alavancagem=False,
        mu_ja_e_log_retorno=False  # Conversão automática
    )
    
    # Otimizar
    resultado = optimizer.otimizar()
    
    # Imprimir resultados
    optimizer.imprimir_resultados(resultado, nomes_ativos=nomes, periodo="ano")
    
    return resultado


def exemplo_alavancagem():
    """Exemplo permitindo alavancagem."""
    
    print("\n╔════════════════════════════════════════════════════════════════╗")
    print("║  EXEMPLO 2: Com Alavancagem Permitida                         ║")
    print("╚════════════════════════════════════════════════════════════════╝\n")
    
    # Usar mesmos parâmetros mas permitindo alavancagem
    retornos_esperados = np.array([0.10, 0.15, 0.08])
    
    B = np.array([
        [0.0, 0.3, 0.0],
        [0.0, 0.0, 0.2],
        [0.0, 0.0, 0.0]
    ])
    
    S = np.diag([0.25**2, 0.30**2, 0.20**2])
    R = 1.02
    
    nomes = ["Growth Stocks", "Small Caps", "Value Stocks"]
    
    optimizer = KellyOptimizer(
        mu=retornos_esperados,
        B=B,
        S=S,
        R=R,
        n_samples=5*10**5,  # Menos amostras para ser mais rápido
        usar_jax=True,
        permitir_alavancagem=True,  # ← Permite emprestar
        mu_ja_e_log_retorno=False
    )
    
    resultado = optimizer.otimizar()
    optimizer.imprimir_resultados(resultado, nomes_ativos=nomes, periodo="ano")
    
    return resultado


def exemplo_sem_jax():
    """Exemplo sem JAX (fallback)."""
    
    print("\n╔════════════════════════════════════════════════════════════════╗")
    print("║  EXEMPLO 3: Sem JAX (Diferenciação Numérica)                  ║")
    print("╚════════════════════════════════════════════════════════════════╝\n")
    
    retornos_esperados = np.array([0.07, 0.09])
    
    B = np.array([
        [0.0, 0.25],
        [0.0, 0.0]
    ])
    
    S = np.diag([0.18**2, 0.22**2])
    R = 1.025
    
    nomes = ["Ativo A", "Ativo B"]
    
    optimizer = KellyOptimizer(
        mu=retornos_esperados,
        B=B,
        S=S,
        R=R,
        n_samples=10**5,  # Menos amostras para compensar
        usar_jax=False,   # ← Sem JAX
        mu_ja_e_log_retorno=False
    )
    
    resultado = optimizer.otimizar()
    optimizer.imprimir_resultados(resultado, nomes_ativos=nomes, periodo="ano")
    
    return resultado


if __name__ == "__main__":
    # Executar todos os exemplos
    resultado1 = exemplo_basico()
    resultado2 = exemplo_alavancagem()
    resultado3 = exemplo_sem_jax()
    
    print("\n✅ Todos os exemplos executados com sucesso!")
