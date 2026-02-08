[README.md](https://github.com/user-attachments/files/25164932/README.md)
# 📊 Kelly Criterion Multivariate Portfolio Optimizer

Implementação do **Critério de Kelly para Portfólios Multivariados** com dependências causais entre ativos, usando equações estruturais lineares e métodos de Monte Carlo.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.20%2B-orange)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 **O que é isto?**

Este projeto implementa uma abordagem sofisticada para **otimização de portfólios de investimento** que:

- ✅ **Maximiza o crescimento geométrico** de longo prazo do capital (Critério de Kelly)
- ✅ **Captura dependências causais** entre ativos (ex: petróleo → companhias aéreas)
- ✅ **Usa Monte Carlo** com 1 milhão de cenários para precisão
- ✅ **Diferenciação automática** (JAX) para otimização ~10x mais rápida
- ✅ **Fácil de usar** com classes Python e type hints

---

## 📚 **Como funciona?**

### Matemática por trás

O modelo otimiza:

$$\max_{f} \quad \mathbb{E}[\ln(W/W_0)]$$

onde:
- $W$ = riqueza final
- $f$ = vetor de alocações nos ativos
- As dependências causais são modeladas por: $Z = (I - B)^{-1}\epsilon$

**Para a teoria completa**, vê o documento [docs/kelly_multivariado.pdf](docs/kelly_multivariado.pdf)

---

## 🚀 **Instalação**

### Requisitos
```bash
pip install numpy scipy
```

### Opcional (recomendado para ~10x speedup)
```bash
pip install jax jaxlib
```

### Clonar o repositório
```bash
git clone https://github.com/alfredo-pinto1/kelly-criterion-portfolio.git
cd kelly-criterion-portfolio
```

---

## 💡 **Uso Rápido**

### Exemplo Básico

```python
from src.kelly_optimizer import KellyOptimizer
import numpy as np

# Definir retornos esperados (forma natural)
retornos_esperados = np.array([0.08, 0.12, 0.06])  # 8%, 12%, 6%

# Matriz causal: como os ativos se influenciam
B = np.array([
    [0.0, 0.2, 0.1],   # Ativo 1 é afetado por 2 e 3
    [0.0, 0.0, 0.15],  # Ativo 2 é afetado por 3
    [0.0, 0.0, 0.0]    # Ativo 3 é independente
])

# Volatilidades individuais
volatilidades = np.array([0.20, 0.25, 0.22])
S = np.diag(volatilidades ** 2)

# Taxa livre de risco: 3% a.a.
R = 1.03

# Criar otimizador
optimizer = KellyOptimizer(
    mu=retornos_esperados,
    B=B,
    S=S,
    R=R,
    usar_jax=True  # Usa JAX se disponível
)

# Otimizar!
resultado = optimizer.otimizar()

# Ver resultados
optimizer.imprimir_resultados(
    resultado, 
    nomes_ativos=["Ações Tech", "Bonds Corp", "Commodities"],
    periodo="ano"
)
```

### Output Esperado

```
📊 ALOCAÇÕES ÓTIMAS:
----------------------------------------------------------------------
  Ações Tech               :  34.52%  █████████████████
  Bonds Corp               :  28.15%  ██████████████
  Commodities              :  15.33%  ███████
  Caixa (Risk-Free)        :  22.00%  ███████████

📈 MÉTRICAS DE PERFORMANCE:
  Taxa de Crescimento: +9.87% por ano
  E[ln(W)]: +0.094123
```

---

## 📖 **Exemplos Avançados**

### 1. Com Alavancagem

```python
optimizer = KellyOptimizer(
    mu=retornos_esperados,
    B=B,
    S=S,
    R=1.02,
    permitir_alavancagem=True  # ← Permite f_caixa < 0
)
```

### 2. Usando Log-Retornos Diretamente

```python
# Se já calculaste os log-retornos
mu_log = np.log(1 + retornos_esperados)

optimizer = KellyOptimizer(
    mu=mu_log,
    B=B,
    S=S,
    R=1.03,
    mu_ja_e_log_retorno=True  # ← Sem conversão
)
```

### 3. Sem JAX (Fallback)

```python
optimizer = KellyOptimizer(
    mu=retornos_esperados,
    B=B,
    S=S,
    R=1.03,
    usar_jax=False,  # ← Usa NumPy
    n_samples=10**5  # Menos amostras para compensar
)
```

**Vê mais exemplos em:** [examples/exemplo_uso.py](examples/exemplo_uso.py)

---

## 🏗️ **Estrutura do Projeto**

```
kelly-criterion-portfolio/
│
├── src/
│   └── kelly_optimizer.py      # Classe principal com toda a lógica
│
├── examples/
│   └── exemplo_uso.py           # Exemplos de uso práticos
│
├── docs/
│   ├── kelly_multivariado.pdf   # Documento teórico completo
│
├── tests/
│   └── test_optimizer.py        # Testes unitários (TODO)
│
├── README.md                     # Este ficheiro
├── requirements.txt              # Dependências
└── LICENSE                       # Licença MIT
```

---

## 🧠 **Conceitos Importantes**

### O que é `mu`?

`mu` representa os **log-retornos esperados** dos ativos:

$$\mu_i = \ln(1 + \text{retorno esperado}_i)$$

**Exemplo:**
- Se esperas 5% de retorno → `mu = ln(1.05) ≈ 0.04879`
- Se esperas 10% de retorno → `mu = ln(1.10) ≈ 0.09531`

**Boa notícia:** A classe converte automaticamente se colocares `mu_ja_e_log_retorno=False`!

### O que é a matriz `B`?

`B` captura **dependências causais** entre ativos:
- `B[i,j]` = quanto o ativo `j` influencia o ativo `i`
- Deve ser **triangular inferior** com diagonal zero (DAG)
- Todos os autovalores devem ter `|λ| < 1` (estabilidade)

**Exemplo:**
```python
B = [[0.0, 0.3, 0.0],   # Ativo 1 ← 30% do Ativo 2
     [0.0, 0.0, 0.2],   # Ativo 2 ← 20% do Ativo 3
     [0.0, 0.0, 0.0]]   # Ativo 3 é independente
```

### O que é a matriz `S`?

`S` é a **matriz de covariância** dos choques idiossincráticos (fatores externos):
- Diagonal: variâncias individuais `σ²`
- Fora da diagonal: correlações entre choques externos

**Exemplo simples (choques independentes):**
```python
S = np.diag([0.20**2, 0.25**2, 0.18**2])  # Volatilidades: 20%, 25%, 18%
```

---

## ⚙️ **API Reference**

### `KellyOptimizer`

```python
class KellyOptimizer(
    mu: Vector,
    B: Matrix,
    S: Matrix,
    R: float,
    n_samples: int = 10**6,
    usar_jax: bool = True,
    permitir_alavancagem: bool = False,
    seed: int = 42,
    mu_ja_e_log_retorno: bool = False
)
```

**Parâmetros:**
- `mu`: Retornos esperados (ou log-retornos se `mu_ja_e_log_retorno=True`)
- `B`: Matriz de coeficientes causais (n×n)
- `S`: Matriz de covariância dos choques (n×n)
- `R`: Fator da taxa livre de risco (ex: `R=1.03` para 3%)
- `n_samples`: Número de cenários Monte Carlo (padrão: 1M)
- `usar_jax`: Se `True`, usa JAX para gradientes exatos
- `permitir_alavancagem`: Se `True`, permite `f_caixa < 0`
- `seed`: Semente para reprodutibilidade
- `mu_ja_e_log_retorno`: Se `False`, converte `mu` automaticamente

**Métodos:**
- `otimizar()` → `OptimizationResult`
- `imprimir_resultados(resultado, nomes_ativos, periodo)`
- `gerar_cenarios()` → `Matrix`

---

## 🔬 **Performance**

### Benchmarks (3 ativos, 1M amostras)

| Método | Tempo | Speedup |
|--------|-------|---------|
| NumPy (diferenciação numérica) | ~45s | 1.0x |
| JAX (gradientes exatos) | ~5s | **9.0x** |

**Recomendação:** Sempre usa JAX se possível!

---

## 🤝 **Contribuir**

Contribuições são bem-vindas! Por favor:

1. Faz fork do repositório
2. Cria um branch: `git checkout -b feature/minha-feature`
3. Commit: `git commit -m 'Adiciona feature X'`
4. Push: `git push origin feature/minha-feature`
5. Abre um Pull Request

---

## 📄 **Licença**

Este projeto está licenciado sob a [MIT License](LICENSE).

---

## 📧 **Contacto**

- **Autor:** Alfredo Pinto
- **Email:** alfredoalmeidapinto@gmail.com
- **LinkedIn:** https://www.linkedin.com/public-profile/settings?lipi=urn%3Ali%3Apage%3Ad_flagship3_profile_self_edit_contact-info%3BEh%2FOAbSAQUiAaPerTDMl2g%3D%3D

---

## 📚 **Referências**

1. **Kelly, J. L.** (1956). "A New Interpretation of Information Rate"
2. **Thorp, E. O.** (2006). "The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market"
3. Documento técnico completo: [docs/kelly_multivariado.pdf](docs/kelly_multivariado.pdf)

---

## ⭐ **Gostaste?**

Se este projeto te foi útil, deixa uma ⭐ no GitHub!
