# Bin Packing de Relíquias

Este projeto foi desenvolvido para a disciplina **SME 0110 - Programação Matemática** e resolve uma variante do problema de empacotamento em caixas (*Bin Packing*). O objetivo é distribuir diferentes tipos de relíquias em caixas de tipos distintos, respeitando suas capacidades e um limite de orçamento.

O projeto compara métodos de resolução exata e heurística para diferentes quantidades de relíquias: 20, 100, 500, 800 e 1000.

## Motivação

Uma empresa de transporte precisa distribuir relíquias em caixas disponíveis. Cada tipo de relíquia possui uma quantidade, peso, volume e valor, enquanto cada tipo de caixa possui uma quantidade máxima disponível, capacidade de peso, capacidade de volume e custo.

Deseja-se utilizar a menor quantidade possível de caixas, evitando desperdício de recursos e mantendo o custo total dentro do orçamento estabelecido. Como a decisão combina a escolha dos tipos de caixas com a distribuição dos itens, o problema é tratado como um modelo de otimização inteira mista.

## Dados do problema

Para cada tipo de relíquia $i \in \{1,\ldots,5\}$ são considerados:

- $q_i$: quantidade disponível;
- $p_i$: peso de uma unidade;
- $v_i$: volume de uma unidade;
- $r_i$: valor de uma unidade.

Para cada tipo de caixa $k \in \{1,\ldots,5\}$ são considerados:

- $l_k$: quantidade máxima disponível;
- $P_k$: capacidade máxima de peso;
- $V_k$: capacidade máxima de volume;
- $c_k$: custo de utilização.

Em uma instância com 20 relíquias, as quantidades de caixa disponíveis são 5, 3, 2, 6 e 4, respectivamente. Nas instâncias maiores, os atributos são gerados a partir de uma divisão aleatória controlada pela semente do gerador.

## Problema de minimização

Definem-se:

- $m_{jk}$: variável binária que indica se a caixa $j$ do tipo $k$ é utilizada;
- $x_{ijk}$: variável inteira que indica quantas relíquias do tipo $i$ são colocadas na caixa $j$ do tipo $k$.

O objetivo é minimizar o número total de caixas utilizadas:

$$
\min Z = \sum_{k=1}^{5}\sum_{j=1}^{l_k} m_{jk}
$$

## Restrições

O modelo implementado em `src/solvers/gurobi.py` considera as seguintes restrições:

### R1. Limite de valor por caixa

A soma dos valores das relíquias armazenadas em uma caixa não pode ultrapassar R$ 45.000:

$$
\sum_{i=1}^{5} r_i x_{ijk} \leq 45000m_{jk},
\quad \forall j,k
$$

### R2. Capacidade de volume

O volume total das relíquias não pode exceder a capacidade da caixa:

$$
\sum_{i=1}^{5} v_i x_{ijk} \leq V_km_{jk},
\quad \forall j,k
$$

### R3. Capacidade de peso

O peso total das relíquias não pode exceder a capacidade da caixa:

$$
\sum_{i=1}^{5} p_i x_{ijk} \leq P_km_{jk},
\quad \forall j,k
$$

### R4. Limite de custo

O custo total das caixas utilizadas deve respeitar o orçamento máximo $C_{max}$:

$$
\sum_{k=1}^{5}\sum_{j=1}^{l_k} c_km_{jk} \leq C_{max}
$$

Para a instância com 20 relíquias, utiliza-se $C_{max}=1100$. Para instâncias maiores, o orçamento é calculado como 60% da soma da quantidade disponível de caixas multiplicada pelo respectivo custo.

### R5. Distribuição de todas as relíquias

Todas as unidades de cada tipo de relíquia devem ser distribuídas exatamente uma vez:

$$
\sum_{k=1}^{5}\sum_{j=1}^{l_k} x_{ijk} = q_i,
\quad \forall i
$$

### R6. Disponibilidade e natureza das variáveis

Uma caixa só pode ser utilizada até o limite disponível para seu tipo:

$$
0 \leq j < l_k
$$

Além disso:

- $m_{jk} \in \{0,1\}$;
- $x_{ijk} \in \mathbb{Z}_{+}$.

## Solvers disponíveis

- **Gurobi:** resolve o modelo exato de programação inteira mista.
- **SCIP:** oferece uma implementação alternativa utilizando outro solver de otimização.
- **Gulosos/heurísticos:** opções previstas para estratégias construtivas e de refinamento da solução.

A implementação atual do modelo Gurobi utiliza limite de tempo de 60 segundos e uma única thread, permitindo a comparação entre soluções ótimas e soluções encontradas pelo limite de tempo.

## Requisitos

É necessário ter Python instalado e um ambiente Python com os seguintes pacotes:

```text
numpy
gurobipy
pyscipopt
```

Também é necessário possuir uma licença adequada para o solver Gurobi, ou então utilizar a licença gratuita disponível para fins acadêmicos.

## Instalação

A partir da raiz do projeto, crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instale os pacotes necessários:

```bash
python3 -m pip install numpy gurobipy pyscipopt
```

## Como executar

### Executar a interface principal

Na raiz do projeto, execute:

```bash
python3 -m src.common
```

Por padrão, o programa executa o Gurobi para todos os casos de teste configurados.

### Escolher os casos de teste

Os casos disponíveis são `20`, `100`, `500`, `800` e `1000`:

```bash
python3 -m src.common --test-cases 20 100
```

Há também instâncias adicionais definidas em JSON:

```bash
python3 -m src.common --instance instances/medium.json
```

### Escolher os solvers

```bash
python3 -m src.common --solvers gurobi scip
```

### Definir o número de threads

```bash
python3 -m src.common --n-threads 4 --solvers gurobi
```

### Executar todas as opções

```bash
python3 -m src.common --test-cases 20 100 500 800 1000 --solvers gurobi scip --n-threads 1
```

## Estrutura do projeto

- `src/common.py`: geração das instâncias, leitura dos argumentos e seleção dos solvers;
- `src/solvers/gurobi.py`: modelagem e resolução com Gurobi;
- `src/solvers/scip.py`: modelagem e resolução com SCIP;
- `src/solvers/heuristics.py`: implementação de estratégias heurísticas;
- `README.md`: documentação do projeto.

## Saída dos resultados

Os modelos podem apresentar:

- quantidade de caixas utilizadas;
- status da solução;
- tempo de resolução;
- custo total das caixas;
- detalhes das relíquias distribuídas em cada caixa;
- gap de otimalidade, quando fornecido pelo solver.

Para o Gurobi, os resultados da instância com 20 relíquias podem ser gravados em `resultado_gurobi_20.json`; o nome é adaptado de acordo com o número total de relíquias da instância executada.
