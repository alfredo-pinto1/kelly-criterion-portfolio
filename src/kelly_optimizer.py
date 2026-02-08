"""
Kelly Criterion Multivariate Portfolio Optimizer
================================================

Este módulo implementa o Critério de Kelly para otimização de portfólios
com dependências causais entre ativos, usando equações estruturais lineares.

Autor: Alfredo Pinto
Data: 2026-02-07
Licença: MIT
"""

from typing import Optional, Dict, List, Tuple
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
import time

# Type aliases para melhor legibilidade
Vector = npt.NDArray[np.float64]
Matrix = npt.NDArray[np.float64]


@dataclass
class OptimizationResult:
    """
    Resultado da otimização de Kelly.
    
    Attributes:
        f_ativos: Alocações ótimas em cada ativo
        f_caixa: Alocação em ativo livre de risco
        taxa_crescimento_periodo: E[ln(W/W_0)] por período
        retorno_geometrico_periodo: exp(E[ln(W)]) - 1
        tempo_otimizacao: Tempo de execução em segundos
        iteracoes: Número de iterações do otimizador
        avaliacoes_funcao: Número de avaliações da função objetivo
        sucesso: Se a otimização convergiu
        valor_objetivo: Valor final da função objetivo
        mu_log_retornos: Log-retornos utilizados
        R: Fator da taxa livre de risco
        n_samples: Número de amostras Monte Carlo
    """
    f_ativos: Vector
    f_caixa: float
    taxa_crescimento_periodo: float
    retorno_geometrico_periodo: float
    tempo_otimizacao: float
    iteracoes: int
    avaliacoes_funcao: int
    sucesso: bool
    valor_objetivo: float
    mu_log_retornos: Vector
    R: float
    n_samples: int


class KellyOptimizer:
    """
    Otimizador de portfólio usando Critério de Kelly com dependências causais.
    
    Esta classe encapsula toda a lógica de otimização, validação e cálculo
    de cenários Monte Carlo.
    
    Example:
        >>> optimizer = KellyOptimizer(
        ...     mu=[0.08, 0.12, 0.06],
        ...     B=matriz_causal,
        ...     S=matriz_covariancia,
        ...     R=1.03,
        ...     usar_jax=True
        ... )
        >>> resultado = optimizer.otimizar()
        >>> optimizer.imprimir_resultados(resultado)
    """
    
    def __init__(
        self,
        mu: Vector,
        B: Matrix,
        S: Matrix,
        R: float,
        n_samples: int = 10**6,
        usar_jax: bool = True,
        permitir_alavancagem: bool = False,
        seed: int = 42,
        mu_ja_e_log_retorno: bool = False
    ):
        """
        Inicializa o otimizador de Kelly.
        
        Args:
            mu: Vetor de retornos esperados ou log-retornos
            B: Matriz de coeficientes causais (n×n)
            S: Matriz de covariância dos choques (n×n)
            R: Fator da taxa livre de risco (R = 1 + taxa)
            n_samples: Número de cenários Monte Carlo
            usar_jax: Se True, usa JAX para gradientes exatos
            permitir_alavancagem: Se True, permite f_caixa < 0
            seed: Semente para reprodutibilidade
            mu_ja_e_log_retorno: Se False, converte mu automaticamente
        """
        self.n = len(mu)
        self.n_samples = n_samples
        self.usar_jax = usar_jax
        self.permitir_alavancagem = permitir_alavancagem
        self.seed = seed
        self.R = R
        
        # Validar e processar entradas
        self._validar_dimensoes(mu, B, S)
        self._validar_taxa_livre_risco(R)
        
        # Converter mu se necessário
        if mu_ja_e_log_retorno:
            self.mu = np.array(mu, dtype=np.float64)
            print("ℹ️  Assumindo que mu já são log-retornos")
        else:
            print("ℹ️  Convertendo retornos para log-retornos...")
            self.mu = self._retornos_para_log_retornos(mu)
        
        self.B = np.array(B, dtype=np.float64)
        self.S = np.array(S, dtype=np.float64)
        
        # Validar matrizes
        self._validar_matriz_causal()
        self._validar_matriz_covariancia()
        
        # Cenários Monte Carlo (gerados sob demanda)
        self._Y_cenarios: Optional[Matrix] = None
    
    def _validar_dimensoes(self, mu: Vector, B: Matrix, S: Matrix) -> None:
        """Valida que todas as dimensões são consistentes."""
        if B.shape != (self.n, self.n):
            raise ValueError(f"B deve ser matriz {self.n}×{self.n}, recebido {B.shape}")
        if S.shape != (self.n, self.n):
            raise ValueError(f"S deve ser matriz {self.n}×{self.n}, recebido {S.shape}")
    
    def _validar_taxa_livre_risco(self, R: float) -> None:
        """Valida que R representa um fator de crescimento válido."""
        if R < 1.0:
            raise ValueError(
                f"R = {R} é inválido! R deve ser >= 1.0\n"
                f"R representa o fator de crescimento: R = 1 + taxa_livre_risco\n"
                f"Exemplos: R=1.00 (0%), R=1.02 (2%), R=1.05 (5%)"
            )
    
    @staticmethod
    def _retornos_para_log_retornos(retornos: Vector) -> Vector:
        """Converte retornos percentuais para log-retornos."""
        retornos_arr = np.asarray(retornos, dtype=np.float64)
        
        if np.any(retornos_arr <= -1.0):
            raise ValueError(
                f"Retorno impossível detectado: {retornos_arr[retornos_arr <= -1.0]}. "
                "Retornos devem ser > -1.0 (> -100%)"
            )
        
        return np.log(1.0 + retornos_arr)
    
    @staticmethod
    def _log_retornos_para_retornos(log_retornos: Vector) -> Vector:
        """Converte log-retornos de volta para retornos percentuais."""
        return np.exp(log_retornos) - 1.0
    
    def _validar_matriz_causal(self, tolerancia: float = 1e-10) -> None:
        """Valida que a matriz B satisfaz condições de estabilidade."""
        I = np.eye(self.n)
        
        # Verificar se (I-B) é invertível
        det_IB = np.linalg.det(I - self.B)
        if np.abs(det_IB) < tolerancia:
            raise ValueError(
                f"Matriz (I-B) é singular (det={det_IB:.2e}). Sistema instável!\n"
                f"Dependências causais criam um loop infinito."
            )
        
        # Verificar autovalores
        autovalores = np.linalg.eigvals(self.B)
        modulos = np.abs(autovalores)
        
        if np.any(modulos >= 1.0):
            idx_problema = np.where(modulos >= 1.0)[0]
            raise ValueError(
                f"Matriz B tem autovalores com |λ| >= 1: {autovalores[idx_problema]}\n"
                f"Para estabilidade, todos devem ter |λ| < 1."
            )
        
        max_autovalor = np.max(modulos)
        print(f"✓ Matriz B é estável. Maior autovalor: |λ|_max = {max_autovalor:.4f}")
    
    def _validar_matriz_covariancia(self) -> None:
        """Valida que S é uma matriz de covariância válida."""
        # Verificar simetria
        if not np.allclose(self.S, self.S.T):
            diff = np.max(np.abs(self.S - self.S.T))
            raise ValueError(
                f"Matriz S não é simétrica! Diferença máxima: {diff:.2e}\n"
                f"S deve satisfazer S = S^T"
            )
        
        # Verificar definição positiva via Cholesky
        try:
            np.linalg.cholesky(self.S)
            print(f"✓ Matriz S é definida positiva")
        except np.linalg.LinAlgError:
            autovalores = np.linalg.eigvals(self.S)
            min_autovalor = np.min(autovalores)
            raise ValueError(
                f"Matriz S não é definida positiva!\n"
                f"Menor autovalor: {min_autovalor:.2e} (deveria ser > 0)"
            )
        
        # Avisar sobre correlações muito altas
        if self.n > 1:
            std = np.sqrt(np.diag(self.S))
            if np.any(std == 0):
                raise ValueError("S tem variância zero em alguma diagonal!")
            
            corr = self.S / np.outer(std, std)
            np.fill_diagonal(corr, 0)
            max_corr = np.max(np.abs(corr))
            
            if max_corr > 0.95:
                print(f"⚠️  AVISO: Correlação muito alta: {max_corr:.3f}")
    
    def gerar_cenarios(self) -> Matrix:
        """
        Gera cenários Monte Carlo para os fatores de crescimento Y.
        
        Returns:
            Matrix (n × n_samples): Fatores de crescimento para cada cenário
        """
        if self._Y_cenarios is not None:
            return self._Y_cenarios
        
        print(f"\n📊 Gerando {self.n_samples:,} cenários para {self.n} ativos...")
        
        np.random.seed(self.seed)
        
        I = np.eye(self.n)
        L_s = np.linalg.cholesky(self.S)
        
        # Gerar choques independentes e correlacioná-los
        epsilon = np.random.normal(0, 1, (self.n, self.n_samples))
        choques = L_s @ epsilon
        
        # Propagar dependências causais
        Z = np.linalg.solve(I - self.B, choques)
        
        # Converter para fatores de crescimento
        self._Y_cenarios = np.exp(self.mu.reshape(-1, 1) + Z)
        
        print(f"✓ Cenários gerados")
        print(f"  Média dos fatores de crescimento Y:")
        for i, media in enumerate(self._Y_cenarios.mean(axis=1)):
            retorno_medio = (media - 1) * 100
            print(f"    Ativo {i+1}: E[Y_{i+1}] = {media:.4f} → {retorno_medio:+.2f}%")
        
        return self._Y_cenarios
    
    def _criar_funcao_objetivo_numpy(self) -> Tuple:
        """Cria função objetivo usando NumPy (diferenciação numérica)."""
        Y = self.gerar_cenarios()
        R = self.R
        
        def objetivo(f: Vector) -> float:
            excessos = Y - R
            riqueza = R + f @ excessos
            
            if np.any(riqueza <= 0):
                return 1e10  # Penalização
            
            return -np.mean(np.log(riqueza))
        
        return objetivo, None
    
    def _criar_funcao_objetivo_jax(self) -> Tuple:
        """Cria função objetivo usando JAX (gradientes exatos)."""
        try:
            import jax
            import jax.numpy as jnp
            from jax import grad, jit
            
            jax.config.update("jax_enable_x64", True)
            
            Y_jax = jnp.array(self.gerar_cenarios(), dtype=jnp.float64)
            R_jax = jnp.array(self.R, dtype=jnp.float64)
            
            @jit
            def objetivo_jax(f):
                excessos = Y_jax - R_jax
                riqueza = R_jax + jnp.dot(f, excessos)
                riqueza = jnp.maximum(riqueza, 1e-10)
                return -jnp.mean(jnp.log(riqueza))
            
            grad_objetivo = jit(grad(objetivo_jax))
            
            def obj_scipy(f):
                return float(objetivo_jax(jnp.array(f, dtype=jnp.float64)))
            
            def grad_scipy(f):
                g = grad_objetivo(jnp.array(f, dtype=jnp.float64))
                return np.array(g, dtype=np.float64)
            
            return obj_scipy, grad_scipy
            
        except ImportError:
            print("⚠️  JAX não disponível, usando NumPy")
            return self._criar_funcao_objetivo_numpy()
    
    def otimizar(self) -> OptimizationResult:
        """
        Executa a otimização de Kelly.
        
        Returns:
            OptimizationResult: Objeto contendo todos os resultados
        """
        from scipy.optimize import minimize
        
        t_inicio = time.time()
        
        # Criar função objetivo
        if self.usar_jax:
            print("\n⚡ Usando JAX: Gradientes exatos via auto-diferenciação")
            obj_func, grad_func = self._criar_funcao_objetivo_jax()
        else:
            print("\n🐢 Usando NumPy: Diferenciação numérica")
            obj_func, grad_func = self._criar_funcao_objetivo_numpy()
        
        # Definir restrições
        if self.permitir_alavancagem:
            constraints = []
            print("💰 Modo: Alavancagem PERMITIDA")
        else:
            constraints = {'type': 'ineq', 'fun': lambda f: 1.0 - np.sum(f)}
            print("🔒 Modo: SEM alavancagem")
        
        # Limites e chute inicial
        bounds = [(0, 1) for _ in range(self.n)]
        f_inicial = np.ones(self.n) / (self.n + 2)
        
        print(f"\n🎯 Otimizando com SLSQP...")
        
        # Otimizar
        resultado_opt = minimize(
            obj_func,
            f_inicial,
            method='SLSQP',
            jac=grad_func,
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'maxiter': 500, 'disp': False}
        )
        
        t_fim = time.time()
        
        # Processar resultados
        if not resultado_opt.success:
            print(f"\n⚠️  AVISO: Otimização não convergiu")
            print(f"   Mensagem: {resultado_opt.message}")
        else:
            print(f"\n✓ Otimização convergiu com sucesso!")
        
        f_ativos = resultado_opt.x
        f_caixa = 1.0 - np.sum(f_ativos)
        
        # Calcular taxa de crescimento
        Y = self.gerar_cenarios()
        riqueza_final = self.R + f_ativos @ (Y - self.R)
        taxa_crescimento = np.mean(np.log(riqueza_final))
        
        return OptimizationResult(
            f_ativos=f_ativos,
            f_caixa=f_caixa,
            taxa_crescimento_periodo=taxa_crescimento,
            retorno_geometrico_periodo=np.exp(taxa_crescimento) - 1,
            tempo_otimizacao=t_fim - t_inicio,
            iteracoes=resultado_opt.nit,
            avaliacoes_funcao=resultado_opt.nfev,
            sucesso=resultado_opt.success,
            valor_objetivo=resultado_opt.fun,
            mu_log_retornos=self.mu,
            R=self.R,
            n_samples=self.n_samples
        )
    
    def imprimir_resultados(
        self,
        resultado: OptimizationResult,
        nomes_ativos: Optional[List[str]] = None,
        periodo: str = "período"
    ) -> None:
        """
        Imprime os resultados da otimização de forma formatada.
        
        Args:
            resultado: Objeto OptimizationResult
            nomes_ativos: Nomes dos ativos (opcional)
            periodo: Descrição do período temporal
        """
        print("\n" + "="*70)
        print("RESULTADOS DA OTIMIZAÇÃO - CRITÉRIO DE KELLY")
        print("="*70)
        
        if nomes_ativos is None:
            nomes_ativos = [f"Ativo {i+1}" for i in range(self.n)]
        
        # Alocações
        print("\n📊 ALOCAÇÕES ÓTIMAS:")
        print("-" * 70)
        
        for nome, alocacao in zip(nomes_ativos, resultado.f_ativos):
            pct = alocacao * 100
            barra = "█" * int(pct / 2)
            print(f"  {nome:25s}: {pct:6.2f}%  {barra}")
        
        f_caixa_pct = resultado.f_caixa * 100
        barra_caixa = "█" * int(abs(f_caixa_pct) / 2)
        print(f"  {'Caixa (Risk-Free)':25s}: {f_caixa_pct:6.2f}%  {barra_caixa}")
        
        print("-" * 70)
        soma = np.sum(resultado.f_ativos) + resultado.f_caixa
        print(f"  {'TOTAL':25s}: {soma*100:6.2f}%")
        
        if resultado.f_caixa < 0:
            print(f"\n  ⚠️  Alavancagem: {abs(f_caixa_pct):.2f}% à taxa R={resultado.R}")
        
        # Métricas
        print("\n📈 MÉTRICAS DE PERFORMANCE:")
        print("-" * 70)
        ret_geo = resultado.retorno_geometrico_periodo * 100
        print(f"  Taxa de Crescimento: {ret_geo:+.4f}% por {periodo}")
        print(f"  E[ln(W)]: {resultado.taxa_crescimento_periodo:+.6f}")
        
        # Retornos esperados
        print(f"\n  Retornos esperados dos ativos:")
        for i, mu_i in enumerate(resultado.mu_log_retornos):
            retorno_i = self._log_retornos_para_retornos(mu_i) * 100
            nome = nomes_ativos[i] if i < len(nomes_ativos) else f"Ativo {i+1}"
            print(f"    {nome:25s}: {retorno_i:+.2f}% (μ={mu_i:.5f})")
        
        taxa_rf = (resultado.R - 1) * 100
        print(f"    {'Taxa livre de risco':25s}: {taxa_rf:+.2f}%")
        
        # Info da otimização
        print("\n⚙️  INFORMAÇÕES DA OTIMIZAÇÃO:")
        print("-" * 70)
        print(f"  Tempo: {resultado.tempo_otimizacao:.3f}s")
        print(f"  Iterações: {resultado.iteracoes}")
        print(f"  Avaliações: {resultado.avaliacoes_funcao}")
        print(f"  Amostras MC: {resultado.n_samples:,}")
        print(f"  Status: {'✓ Sucesso' if resultado.sucesso else '✗ Falhou'}")
        
        print("="*70 + "\n")
