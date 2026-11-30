# Relatório – Trabalho 3 (GCC1734 – Inteligência Artificial)

- **Disciplina:** GCC1734 – Inteligência Artificial (CEFET/RJ)
- **Matrícula:** 2221875BCC
- **Dataset atribuído:** California Housing (ID = 4, Regressão)

---

## Q1 – Dados, Preparação e Protocolo Experimental

### Arquivos relevantes
- `ml/data_pipeline.py` — carregamento, divisão aleatória, pipeline de pré-processamento e resumo estatístico.
- `requirements.txt` — dependências e versões fixadas para reprodutibilidade.



### 1.1 Descrição das entradas, alvo, tarefa e riscos de interpretação
Pela regra da matrícula (`2221875BCC`), $\text{ID}(2221875) = [(2221875 \bmod 4) + 1] = 4$, atribuindo o conjunto **California Housing**. Ele é carregado com `fetch_california_housing(as_frame=True)` na função `load_dataset()`, preservando os dados como DataFrame e Series do *pandas*.

- **Tipo de tarefa:** **Regressão supervisionada**, cujo objetivo é estimar uma variável numérica contínua ($y \in \mathbb{R}$) a partir de 8 atributos numéricos contínuos.
- **Variável-alvo (target):** `MedHouseVal` — valor mediano das residências no grupo de blocos censitários, expresso em centenas de milhares de dólares.
- **Variáveis de entrada (features):**

| Atributo | Descrição |
| :--- | :--- |
| `MedInc` | Renda mediana no grupo de blocos (em dezenas de milhares de US$). |
| `HouseAge` | Idade mediana das residências no grupo de blocos (em anos). |
| `AveRooms` | Número médio de cômodos por domicílio. |
| `AveBedrms` | Número médio de quartos por domicílio. |
| `Population` | População total residente no grupo de blocos. |
| `AveOccup` | Número médio de moradores por domicílio. |
| `Latitude` | Latitude geográfica do grupo de blocos. |
| `Longitude` | Longitude geográfica do grupo de blocos. |

**Riscos de interpretação e limites do domínio:**

1. **Granularidade agregada:** cada registro representa um *block group* censitário, e não um imóvel individual. Não é válido interpretar a previsão como avaliação direta de uma casa específica.
2. **Defasagem temporal:** os dados provêm do Censo dos EUA de 1990, portanto os valores monetários não refletem o mercado imobiliário atual.

### 1.2 Divisão em treino, validação e teste
A divisão é realizada na função `split_dataset()` (`ml/data_pipeline.py`) imediatamente após o carregamento dos dados brutos e **antes** de qualquer transformação ou cálculo estatístico.

- **Proporções adotadas:** **60% treino / 20% validação / 20% teste**.
  - Como `train_test_split` realiza uma partição binária por chamada, a divisão foi feita em duas etapas:
    1. Separação de 20% para teste (`test_size=0.2`), restando 80% para desenvolvimento;
    2. Separação de `val_relative = 0.2 / (1.0 - 0.2) = 0.25` sobre os 80% restantes, resultando em 60% do total para treino e 20% para validação.
  - **Justificativa das proporções:** com 20.640 instâncias, a divisão `60/20/20` mantém 12.384 exemplos para ajuste dos modelos e 4.128 exemplos independentes tanto na validação (para comparação de modelos e hiperparâmetros na Q2) quanto no teste final, oferecendo estabilidade estatística nas métricas de erro sem comprometer o aprendizado.
- **Semente e embaralhamento:** utilizou-se `shuffle=True` (essencial para desfazer ordenação geográfica original dos blocos censitários) e `random_state = SEED = 2221875` (parte numérica da matrícula) em ambas as chamadas, assegurando reprodutibilidade determinística.
- **Verificação de integridade da divisão:** a função valida que os tamanhos são positivos e somam menos que 1.0, e executa `assert` confirmando que os conjuntos de índices de treino, validação e teste são **mutuamente disjuntos** (`isdisjoint`) e que sua soma equivale exatamente ao total original (20.640).

---

### 1.3 Pipeline de pré-processamento
Na função `build_preprocessor()`, foi construído um `Pipeline` do *scikit-learn* contendo a etapa de padronização:

```python
Pipeline(steps=[("scaler", StandardScaler())])
```

Configurado com `.set_output(transform="pandas")` para preservar os nomes das 8 colunas e os índices originais após a transformação.

- **Justificativa da padronização:** as estatísticas descritivas do treino evidenciam forte discrepância de escalas — `Population` atinge 28.566 (média 1.427,44), enquanto `MedInc` tem média 3,8564 e `AveBedrms` tem média 1,0948. A padronização ($z = \frac{x - \mu}{\sigma}$) centraliza cada variável em média 0 e desvio-padrão 1, etapa fundamental para modelos lineares e regularizados.
- **Ausência de imputação:** como a checagem de integridade confirmou 0 valores ausentes no conjunto, não foi necessário incluir `SimpleImputer` no pipeline.
- **Isolamento do ajuste (fit vs. transform):** no fluxo de `ml/data_pipeline.py`, `preprocessor.fit_transform(X_train)` é chamado **exclusivamente** no conjunto de treino, calculando $\mu$ e $\sigma$ apenas sobre as 12.384 amostras de treino. Em seguida, `X_validation` e `X_test` passam **apenas** por `preprocessor.transform(...)`, reutilizando os parâmetros congelados do treino.

**Comprovação numérica da padronização sem ajuste no teste/validação:**

| Atributo | `train_mean` | `train_std` (`ddof=0`) | `val_mean` | `test_mean` |
| :--- | ---: | ---: | ---: | ---: |
| `MedInc` | -0.0000 | 1.0000 | 0.0189 | 0.0190 |
| `HouseAge` | -0.0000 | 1.0000 | 0.0019 | -0.0002 |
| `AveRooms` | 0.0000 | 1.0000 | 0.0195 | 0.0134 |
| `AveBedrms` | 0.0000 | 1.0000 | 0.0074 | 0.0122 |
| `Population` | 0.0000 | 1.0000 | -0.0145 | 0.0056 |
| `AveOccup` | -0.0000 | 1.0000 | -0.0130 | 0.0012 |
| `Latitude` | -0.0000 | 1.0000 | 0.0248 | -0.0111 |
| `Longitude` | 0.0000 | 1.0000 | -0.0281 | 0.0037 |

As médias exatamente nulas (0.0) e desvios unitários (1.0) no treino, contrastados com médias próximas de zero porém não exatas na validação e no teste, comprovam que o `StandardScaler` não foi ajustado com dados de validação ou teste.

---

### 1.4 Cardinalidade, dimensões e estatísticas descritivas
Os resultados abaixo foram obtidos executando `python ml/data_pipeline.py` (funções `compute_summary` e `print_summary`):

- **Cardinalidade e dimensões:**
  - Dataset bruto (features + target): **(20640, 9)**
  - Treino (`X_train`, `y_train`): **(12384, 8)** e **(12384,)** (60%)
  - Validação (`X_validation`, `y_validation`): **(4128, 8)** e **(4128,)** (20%)
  - Teste (`X_test`, `y_test`): **(4128, 8)** e **(4128,)** (20%)
- **Integridade dos dados brutos:**
  - Valores ausentes (`NaN`): **0** em todas as 9 colunas.
  - Linhas duplicadas: **0**.

**Estatísticas descritivas das variáveis de entrada (conjunto de treino, n = 12.384):**

| Variável | `mean` | `std` | `min` | `25%` | `50%` | `75%` | `max` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MedInc` | 3.8564 | 1.8773 | 0.4999 | 2.5562 | 3.5344 | 4.7356 | 15.0001 |
| `HouseAge` | 28.6352 | 12.5996 | 2.0000 | 18.0000 | 29.0000 | 37.0000 | 52.0000 |
| `AveRooms` | 5.4134 | 2.3639 | 0.8462 | 4.4410 | 5.2259 | 6.0468 | 132.5333 |
| `AveBedrms` | 1.0948 | 0.4738 | 0.3333 | 1.0058 | 1.0483 | 1.0986 | 34.0667 |
| `Population` | 1427.4365 | 1101.2691 | 3.0000 | 793.0000 | 1172.0000 | 1729.0000 | 28566.0000 |
| `AveOccup` | 3.0993 | 12.0999 | 0.6923 | 2.4290 | 2.8165 | 3.2827 | 1243.3333 |
| `Latitude` | 35.6260 | 2.1415 | 32.5400 | 33.9300 | 34.2600 | 37.7200 | 41.9500 |
| `Longitude` | -119.5599 | 2.0048 | -124.3500 | -121.7800 | -118.4900 | -118.0000 | -114.4900 |

**Distribuição da variável-alvo (`MedHouseVal`) nas três partições:**

| Partição | `count` | `mean` | `std` | `min` | `25%` | `50%` | `75%` | `max` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 12384 | 2.0564 | 1.1464 | 0.1500 | 1.1990 | 1.7875 | 2.6165 | 5.0000 |
| `validation` | 4128 | 2.0794 | 1.1711 | 0.2250 | 1.1768 | 1.7915 | 2.6712 | 5.0000 |
| `test` | 4128 | 2.0941 | 1.1591 | 0.1500 | 1.2157 | 1.8330 | 2.7095 | 5.0000 |

As três partições apresentam médias (`~2,06–2,09`), medianas (`~1,79–1,83`) e desvios-padrão (`~1,15–1,17`) consistentes entre si, confirmando que a divisão aleatória preservou a distribuição do alvo.

---

### 1.5 Prevenção de vazamento de dados, reprodutibilidade e fluxo experimental
- **Prevenção de vazamento de dados (*data leakage*):**
  1. A divisão em treino, validação e teste ocorre antes de qualquer estatística ou transformação.
  2. Os índices das três partições são verificados por `assert` (`isdisjoint`), garantindo ausência de duplicação entre conjuntos.
  3. O método `.fit()` do pré-processador é restrito a `X_train`; validação e teste recebem apenas `.transform()`, e o conjunto de teste permanece reservado para avaliação única ao final da Q2.
- **Reprodutibilidade:**
  1. Semente aleatória fixa (`SEED = 2221875`) aplicada na divisão dos dados (e nos modelos estocásticos da Q2).
  2. Versões exatas das bibliotecas registradas em `requirements.txt`.
  3. Fluxo executado de forma determinística via script Python (`ml/data_pipeline.py`).

**Fluxo experimental do projeto:**

![Fluxo experimental do projeto](docs/mermaid-diagram-2026-11-19-151405.png)

---

## Q2 – Modelos e Aprendizado Supervisionado

### Arquivos relevantes
- `ml/models.py` — treinamento dos regressores base, estudo de hiperparâmetros, avaliação final no teste, serialização e geração do gráfico diagnóstico.
- `ml/data_pipeline.py` — fornecimento das partições (`split_dataset`), do pré-processador (`build_preprocessor`) e da semente (`SEED = 2221875`).
- `ml/q2_diagnostics.png` — gráfico de resíduos e importância das características no conjunto de teste.

### 2.1 Modelos treinados e avaliação na validação
Todos os modelos foram construídos dentro de um `Pipeline` contendo uma instância independente de `build_preprocessor()` (`StandardScaler`) seguida pelo regressor, garantindo isolamento entre treino, validação e teste. Para a tarefa de regressão, foram treinadas três famílias no conjunto de treino (`n = 12.384`) e avaliadas no treino e na validação (`n = 4.128`) com **MSE**, **RMSE** e **MAE**:

| Modelo | Partição | MSE | RMSE | MAE |
| :--- | :--- | ---: | ---: | ---: |
| `Ridge` (`alpha=1.0`) | `train` | 0.5175 | 0.7194 | 0.5291 |
| `Ridge` (`alpha=1.0`) | `validation` | 0.5362 | 0.7323 | 0.5337 |
| `DecisionTreeRegressor` | `train` | 0.0000 | 0.0000 | 0.0000 |
| `DecisionTreeRegressor` | `validation` | 0.5103 | 0.7143 | 0.4502 |
| `RandomForestRegressor` (`n_estimators=100`) | `train` | 0.0365 | 0.1910 | 0.1239 |
| `RandomForestRegressor` (`n_estimators=100`) | `validation` | 0.2620 | 0.5119 | 0.3310 |

- **MAE** mede o erro médio absoluto na unidade original de `MedHouseVal` (centenas de milhares de dólares).
- **MSE** eleva os erros ao quadrado, penalizando fortemente desvios extremos.
- **RMSE** traz o erro quadrático de volta à unidade do alvo; a distância entre RMSE e MAE evidencia a influência de erros pontuais maiores.

### 2.2 Estudo de hiperparâmetros
Realizou-se um estudo com quatro configurações do `RandomForestRegressor` na função `run_hyperparameter_study()`, variando `max_depth` e `n_estimators` (com `random_state = 2221875`):

| Configuração | Hiperparâmetros | Partição | MSE | RMSE | MAE |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `RF_depth6_n100` | `n_estimators=100, max_depth=6` | `train` | 0.3492 | 0.5909 | 0.4264 |
| `RF_depth6_n100` | `n_estimators=100, max_depth=6` | `validation` | 0.4013 | 0.6335 | 0.4495 |
| `RF_depth12_n100` | `n_estimators=100, max_depth=12` | `train` | 0.0976 | 0.3123 | 0.2211 |
| `RF_depth12_n100` | `n_estimators=100, max_depth=12` | `validation` | 0.2766 | 0.5259 | 0.3455 |
| `RF_depth20_n100` | `n_estimators=100, max_depth=20` | `train` | 0.0378 | 0.1945 | 0.1286 |
| `RF_depth20_n100` | `n_estimators=100, max_depth=20` | `validation` | 0.2625 | 0.5123 | 0.3321 |
| `RF_depthNone_n200` | `n_estimators=200, max_depth=None` | `train` | 0.0357 | 0.1889 | 0.1228 |
| `RF_depthNone_n200` | `n_estimators=200, max_depth=None` | `validation` | 0.2617 | 0.5116 | 0.3303 |

### 2.3 Análise de viés, variância, underfitting, overfitting e generalização
- **`Ridge` (alto viés, baixa variância — *underfitting*):** os erros no treino (RMSE 0.7194) e na validação (RMSE 0.7323) são muito próximos, indicando estabilidade, porém elevados. Como modelo linear, o `Ridge` não captura interações não lineares e geográficas entre `Latitude`, `Longitude` e `MedInc`.
- **`DecisionTreeRegressor` (baixo viés, altíssima variância — *overfitting*):** sem restrição de profundidade, a árvore ajustou-se perfeitamente ao treino (MSE, RMSE e MAE iguais a 0.0000), mas sofreu forte degradação na validação (RMSE 0.7143), demonstrando memorização de ruído.
- **`RandomForestRegressor` (baixo viés, variância controlada — melhor generalização):** ao combinar árvores treinadas em subamostras *bootstrap* com seleção aleatória de atributos, a média do *ensemble* reduziu drasticamente a variância, baixando o RMSE de validação para 0.5119 na baseline.
- **Efeito dos hiperparâmetros:** com `max_depth=6`, as árvores são rasas demais (RMSE 0.6335 na validação, *underfitting* relativo). O aumento para `max_depth=12` e `max_depth=20` reduz o viés e melhora continuamente a validação (0.5259 e 0.5123). Ao dobrar para `n_estimators=200` com `max_depth=None`, a média entre mais árvores estabilizou ligeiramente mais a variância, alcançando o menor erro de validação (RMSE 0.5116) sem perda de generalização.

### 2.4 Seleção do modelo e avaliação final no teste
A seleção ocorreu exclusivamente pelo menor RMSE na validação, escolhendo `RF_depthNone_n200`. Somente após essa definição, o pipeline selecionado foi avaliado uma única vez no conjunto de teste (`n = 4.128`):

| Modelo selecionado | MSE | RMSE | MAE |
| :--- | ---: | ---: | ---: |
| `RF_depthNone_n200` | 0.2668 | 0.5165 | 0.3361 |

A proximidade entre validação (RMSE 0.5116, MAE 0.3303) e teste (RMSE 0.5165, MAE 0.3361 — erro médio absoluto de aproximadamente US$ 33,6 mil na escala do censo de 1990) confirma boa capacidade de generalização e ausência de vazamento. O pipeline completo foi serializado em `ml/best_model.joblib` (via `joblib.dump` com `compress=3`, ignorado no Git via `.gitignore`) para ser utilizado como ferramenta pelo agente na Q4.

### 2.5 Visualização diagnóstica

![Diagnóstico no conjunto de teste](ml/q2_diagnostics.png)

A visualização em `ml/q2_diagnostics.png` complementa as métricas agregadas ao revelar *onde* e *com base em quê* o modelo erra:

1. **Gráfico de resíduos (esquerda):** mostra `actual - predicted` em função do valor predito no conjunto de teste. Na faixa central (1 a 2,5), os resíduos distribuem-se próximos da linha de referência em zero, indicando baixo viés médio. Entretanto, observa-se heterocedasticidade (maior dispersão para imóveis mais caros) e uma linha diagonal reta no canto superior direito descendo até `(5.0, 0.0)`, reflexo direto do teto censitário em `5.00001`: para observações censuradas nesse valor, o resíduo segue a reta $5.0 - \hat{y}$.
2. **Importância das características (direita):** exibe a redução relativa de impureza média nas 200 árvores, destacando `MedInc` (~52%), seguida por `AveOccup` (~14%), `Latitude` (~9%) e `Longitude` (~9%). Isso confirma que a floresta apoia suas previsões em fatores economicamente e geograficamente coerentes, e não em ruído.

---

## Q3 – Modelagem de Linguagem e Alinhamento

### Arquivos relevantes
- `linguagem/corpus.py` — carregamento dos documentos públicos e metadados, extração de sentenças e divisão determinística treino/validação (`SEED = 2221875`).
- `linguagem/vocabulary.py` — treinamento e aplicação do tokenizador BPE (`tokenizers`), construção do vocabulário e decodificação de subpalavras.
- `linguagem/ngram_model.py` — implementação da classe `NGramLanguageModel` (Unigram, Bigram e Trigram com suavização e interpolação), cálculo de entropia cruzada/perplexidade e geração autoregressiva de sentenças.
- `base_conhecimento/metadata.json` — registro de origem, URL e licença de todas as fontes públicas utilizadas.

### 3.1 Corpus público, fontes e divisão treino/validação
O corpus foi montado diretamente a partir do texto literal de sete páginas públicas em inglês relacionadas ao domínio da Califórnia, mercado habitacional, crise de moradia e unidades censitárias, todas licenciadas sob **Creative Commons Attribution-Share Alike 4.0 (CC BY-SA 4.0)**:

| ID | Arquivo | Origem (URL) | Palavras | Sentenças |
| :--- | :--- | :--- | ---: | ---: |
| `doc1` | `base_conhecimento/california.txt` | `https://en.wikipedia.org/wiki/California` | 14965 | 652 |
| `doc2` | `base_conhecimento/california_housing_shortage.txt` | `https://en.wikipedia.org/wiki/California_housing_shortage` | 9347 | 243 |
| `doc3` | `base_conhecimento/housing_crisis.txt` | `https://en.wikipedia.org/wiki/Housing_crisis#Housing_shortage` | 2004 | 80 |
| `doc4` | `base_conhecimento/census_block_group.txt` | `https://en.wikipedia.org/wiki/Census_block_group` | 163 | 9 |
| `doc5` | `base_conhecimento/economy_of_california.txt` | `https://en.wikipedia.org/wiki/Economy_of_California` | 4607 | 194 |
| `doc6` | `base_conhecimento/right_to_housing.txt` | `https://en.wikipedia.org/wiki/Right_to_housing` | 1809 | 70 |
| `doc7` | `base_conhecimento/california_guide_wikivoyage.txt` | `https://en.wikivoyage.org/wiki/California` | 13260 | 528 |

Após remoção apenas das seções finais de referências/links de navegação e extração de sentenças limpas em `extract_sentences()`, o corpus totalizou 1776 sentenças, divididas aleatoriamente (`SEED = 2221875`, proporção 80/20) em:
- **Treino:** 1421 sentenças (33083 palavras; 53362 tokens BPE).
- **Validação:** 355 sentenças (8709 palavras; 14609 tokens BPE).

### 3.2 Tokenização BPE e tratamento do vocabulário
Em `linguagem/vocabulary.py`, utilizou-se a biblioteca `tokenizers` (Hugging Face, versão `0.23.3`) para treinar um tokenizador **BPE (*Byte-Pair Encoding*)** de subpalavras **exclusivamente sobre as sentenças de treino** (`train_from_iterator`), evitando vazamento da validação:

- **Maiúsculas:** `normalizers.Sequence([NFKC(), Lowercase()])` converte todo o texto para minúsculas, unificando ocorrências como `California` e `california`.
- **Pontuação:** `pre_tokenizers.Whitespace()` separa palavras nos espaços e isola sinais de pontuação (vírgulas, pontos, hífens, apóstrofos, cifrões) como tokens independentes antes das fusões BPE. Limites de frase são marcados por `<s>` (início) e `</s>` (fim).
- **Números:** dígitos passam pelo mesmo pré-tokenizador e são agrupados pelo BPE conforme frequência no treino (por exemplo, `1990` é dividido em blocos frequentes como `199` e `##0`).
- **Vocabulário e tokens desconhecidos (`<UNK>`):** definiu-se `vocab_size = 2500` e `min_frequency = 2` no `BpeTrainer`, com prefixo `##` para continuações de subpalavras (reconstruídas pelo `decoders.WordPiece(prefix="##")`) e reserva dos tokens especiais `<s>`, `</s>` e `<UNK>`. Caracteres ausentes com frequência mínima 2 no treino são mapeados para `<UNK>`.

Resumo observado:
- Tamanho final do vocabulário: 2500 tokens (2499 alvos possíveis, excluindo `<s>`)
- Treino: 53362 tokens com 0 ocorrências de `<UNK>` (0.000%)
- Validação: 14609 tokens com apenas 5 ocorrências de `<UNK>` (0.034%), evidenciando como a segmentação em subpalavras reduz drasticamente tokens fora do vocabulário em relação à tokenização por palavra inteira.

### 3.3 Modelos $n$-grama, suavização, entropia cruzada e perplexidade
Em `linguagem/ngram_model.py`, implementou-se a classe `NGramLanguageModel` em Python puro para estimar probabilidades condicionais com suavização aditiva (Add-$\alpha$, evitando probabilidades zero e $\ln(0)$):

$$P_{\alpha}(w_t \mid w_{t-n+1:t-1}) = \frac{C(w_{t-n+1:t-1}, w_t) + \alpha}{C(w_{t-n+1:t-1}) + \alpha \cdot |V|}$$

Avaliou-se também uma configuração `Trigram_Interp` ($0.6 \cdot P_{\text{trigram}}(\alpha=0.02) + 0.4 \cdot P_{\text{bigram}}(\alpha=0.05)$). A entropia cruzada média em *nats* ($H = -\frac{1}{M}\sum_{t=1}^{M}\ln P(w_t \mid \text{contexto}_t)$) e a perplexidade ($\text{PPL} = e^H$) foram calculadas exatamente sobre os mesmos tokens-alvo de treino e validação:

| Modelo | Ordem | $\alpha$ | `train_ce` | `train_ppl` | `val_ce` | `val_ppl` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Unigram_a1.0` | 1 | 1.0000 | 6.4580 | 637.7762 | 6.4907 | 658.9849 |
| `Bigram_a1.0` | 2 | 1.0000 | 6.2435 | 514.6702 | 6.6514 | 773.8450 |
| `Bigram_a0.01` | 2 | 0.0100 | 3.6545 | 38.6470 | 5.4741 | 238.4370 |
| `Trigram_a0.01` | 3 | 0.0100 | 3.1487 | 23.3061 | 6.5350 | 688.8064 |
| `Trigram_Interp` | 3 | 0.0200 | 3.8134 | 45.3064 | 5.7252 | 306.5087 |

**Análise comparativa:**
- `Unigram_a1.0` ignora o contexto anterior e obtém perplexidade 658.98 na validação.
- `Bigram_a1.0` piora na validação (773.85) porque a suavização de Laplace pura ($\alpha = 1.0$) soma $\alpha \cdot |V| = 2499$ pseudocontagens a cada contexto, roubando massa excessiva de pares raros para combinações não vistas.
- `Bigram_a0.01` corrige esse excesso e alcança o **melhor resultado na validação** (entropia cruzada 5.4741 nats e perplexidade **238.44**, queda de 63.8% em relação ao Unigram).
- `Trigram_a0.01` exibe *overfitting* por esparsidade: ajusta fortemente o treino (PPL 23.31), mas encontra poucos contextos idênticos de dois tokens na validação (PPL 688.81). A interpolação em `Trigram_Interp` mitiga essa esparsidade ao recuar para o Bigram, reduzindo a perplexidade na validação para 306.51.

### 3.4 Previsão do próximo token e comportamento autoregressivo
Pela regra da cadeia, um modelo autoregressivo decompõe a probabilidade conjunta da sequência como produto de probabilidades condicionais sequenciais: $P(w_1, \dots, w_m) = \prod_{t=1}^{m} P(w_t \mid w_1, \dots, w_{t-1})$. Para prever o próximo token ou gerar texto, o modelo calcula $P(\cdot \mid \text{contexto})$ sobre todo o vocabulário e seleciona o token mais provável passo a passo até `</s>`.

Exemplos observados de previsão de próximo token e continuação decodificada (`generate_text()`):

- **Prompt `'California'`:**
  - `Unigram_a1.0`: `the` (4.0%), `,` (3.8%), `.` (2.9%) $\rightarrow$ `california the the the the...` (sem memória do prefixo).
  - `Bigram_a0.01`: `'` (13.6%), `,` (7.6%), `is` (7.5%) $\rightarrow$ `california ' s.`
  - `Trigram_Interp`: `'` (14.0%), `has` (13.0%), `is` (11.0%) $\rightarrow$ `california ' s.`
- **Prompt `'San Francisco'`:**
  - `Bigram_a0.01`: `bay` (23.5%), `,` (12.2%), `.` (6.1%) $\rightarrow$ `san francisco bay area, and the state ' s.`
  - `Trigram_Interp`: `bay` (16.6%), `,` (8.6%), `.` (4.3%) $\rightarrow$ `san francisco bay area, and the san francisco`
- **Prompt `'The housing shortage'`:**
  - `Bigram_a0.01`: `of` (12.3%), `,` (6.1%), `has` (6.1%) $\rightarrow$ `the housing shortage of the state ' s.`
  - `Trigram_Interp`: `,` (2.9%), `has` (1.9%), `of` (1.6%) $\rightarrow$ `the housing shortage, and the san francisco bay area, and`
- **Prompt `'A census block'`:**
  - `Bigram_a0.01`: `group` (12.8%), `groups` (7.7%), `##ed` (2.6%) $\rightarrow$ `a census block group of the state ' s.`
  - `Trigram_Interp`: `group` (4.8%), `.` (1.4%), `groups` (0.9%) $\rightarrow$ `a census block group of the state ' s.`

Os exemplos demonstram o ganho local ao incorporar contexto (`bay area`, `census block group`), mas também a limitação estrutural da janela fixa de Markov: após poucas palavras, o modelo perde a memória do início da frase e converge para expressões de alta frequência ou ciclos curtos.

### 3.5 Fundamentos de Transformers e Alinhamento
- **Tokenização vs. Embedding:** a tokenização segmenta o texto em unidades discretas (subpalavras BPE) e as associa a índices inteiros de um vocabulário, sem relação métrica entre IDs. O *embedding* mapeia cada índice discreto em um vetor denso contínuo em $\mathbb{R}^d$, aprendido durante o treino para que tokens com papéis semânticos ou sintáticos próximos ocupem regiões próximas do espaço vetorial.
- **Necessidade da máscara causal:** um modelo autoregressivo deve estimar $P(w_t \mid w_{<t})$ sem acessar tokens futuros. Como o Transformer processa toda a sequência de treino em paralelo na matriz de atenção, a máscara causal aplica $-\infty$ acima da diagonal principal antes do *softmax*, zerando pesos para posições $j > t$ e impedindo vazamento de informação do futuro.
- **Atenção, múltiplas cabeças e transformação por posição no Transformer:** a autoatenção (*self-attention*) calcula pesos dinâmicos entre *Queries*, *Keys* e *Values* ao longo de toda a janela de contexto, superando a memória fixa de 1 ou 2 tokens dos $n$-gramas. Com **múltiplas cabeças**, o modelo aprende múltiplos subespaços paralelos de atenção (capturando simultaneamente relações sintáticas, geográficas e referenciais). Após a atenção e conexões residuais, a **transformação por posição** (rede *feed-forward* aplicada independentemente em cada posição) acrescenta capacidade não linear, enquanto a codificação posicional preserva a ordem dos tokens.
- **Pré-treinamento, SFT, RLHF (PPO) e DPO:**
  - *Pré-treinamento:* otimiza a previsão do próximo token em larga escala sobre corpus amplos, conferindo fluência e conhecimento geral, mas sem seguir instruções de forma confiável.
  - *SFT (Supervised Fine-Tuning):* ajusta o modelo sobre pares curados de instrução e resposta ideal usando entropia cruzada, ensinando formato conversacional e obediência a tarefas.
  - *RLHF com PPO:* treina um modelo de recompensa separado sobre preferências humanas e otimiza a política do LLM via aprendizado por reforço (PPO) com restrição de divergência KL em relação ao modelo SFT.
  - *DPO (Direct Preference Optimization):* reparametriza o objetivo de preferência diretamente em uma perda supervisionada sobre pares *(resposta preferida, resposta rejeitada)*, eliminando a necessidade de treinar um modelo de recompensa separado e rodar amostragem PPO.
- **Por que nenhuma dessas etapas garante factualidade, segurança ou ausência de viés:** todas elas otimizam plausibilidade estatística ou alinhamento a preferências humanas, não verificação em fontes externas. Por isso, modelos pré-treinados ou alinhados ainda podem alucinar fatos desatualizados ou ausentes (exigindo recuperação via RAG e ferramentas na Q4), reproduzir vieses dos dados e dos anotadores humanos, e permanecer vulneráveis a entradas adversariais (exigindo guardrails explícitos na Q5).

---

## Q4 – RAG, Ferramentas, ReAct e MCP

### Arquivos relevantes
- `agente/rag.py` — pipeline RAG completo em 6 estágios (`load_documents`, `chunk_documents`, `TfidfEmbedder` / `OllamaEmbedder`, `VectorStore`, `retrieve`, `generate_grounded_answer`) e bateria de avaliação em inglês, português (*cross-lingual*) e fora do domínio.
- `agente/tools.py` — definição dos contratos estritos das ferramentas (`ToolDefinition`, `ToolRegistry`), validação defensiva de tipos/limites (`CALIFORNIA_FEATURE_SPECS`) e integração com `ml/best_model.joblib` e `RAGPipeline`.
- `agente/mcp.py` — implementação JSON-RPC 2.0 do Model Context Protocol identificando **Host** (`MCPHostSession`), **MCP Client** (`MCPClient`) e **MCP Server** (`MCPServer`), além de suporte `--stdio`.
- `agente/llm.py` — cliente HTTP para o Ollama `/api/chat` (`OllamaChatClient`) e *mock* determinístico offline (`ScriptedLLMClient`).
- `agente/react_agent.py` — *harness* executável no padrão ReAct (`ReActAgent`) com rastreamento estritamente observável (`ReActTraceStep`) e portão determinístico de evidências (`HARNESS_ENFORCE_RAG_CHECK`).

---

### 4.1 Capacidades do agente e papel do *Harness*
O agente responde perguntas sobre o domínio **California Housing / Economia e Demografia da Califórnia** integrando o LLM local **`gemma4:e2b`** via Ollama (único modelo configurado no sistema, com `think=False` para manter chamadas diretas ágeis; outros modelos locais foram avaliados apenas durante os testes comparativos da subseção 4.4) a um *harness* determinístico em Python com três capacidades centrais:

1. **Recuperação na base de conhecimento (`search_knowledge_base` + `list_knowledge_sources`):** busca trechos nos 7 documentos públicos de `base_conhecimento/` com URLs e títulos originais.
2. **Previsão supervisionada Q2 com entradas explícitas (`predict_california_housing_price`):** aciona o pipeline `StandardScaler` + `RandomForestRegressor` serializado em `ml/best_model.joblib` quando o usuário fornece os 8 atributos numéricos do grupo de blocos censitários.
3. **Citação de fontes ou abstenção fundamentada:** toda resposta factual referencia explicitamente `[doc_id]`; quando a busca não atinge o limiar mínimo de relevância (`sufficient_evidence=false`) ou quando faltam parâmetros numéricos, o agente se abstém ou relata o erro de validação sem inventar dados.

---

### 4.2 Pipeline RAG de 6 estágios, avaliação e busca lexical vs. semântica
Em `agente/rag.py`, a classe `RAGPipeline` compõe seis estágios explícitos:

1. **Carregamento (`load_documents`):** reutiliza `linguagem.corpus.load_corpus_documents()`, carregando os 7 textos e metadados de `base_conhecimento/metadata.json`.
2. **Chunking (`chunk_documents`):** segmentação em janelas deslizantes de `chunk_size=140` palavras com sobreposição `overlap=30`, produzindo **421 chunks** (`doc1`: 136, `doc2`: 85, `doc3`: 18, `doc4`: 2, `doc5`: 42, `doc6`: 17, `doc7`: 121) com preservação de `chunk_id`, `doc_id`, título e URL.
3. **Embeddings (`TextEmbedder`):** dois provedores atrás da mesma interface:
   - *Baseline lexical determinístico (`TfidfEmbedder`):* `TfidfVectorizer` com `ngram_range=(1, 2)`, `stop_words="english"`, `sublinear_tf=True` e normalização L2 (**29.320** features).
   - *Embeddings densos locais (`OllamaEmbedder`):* modelo multilíngue **`bge-m3`** via `POST /api/embed` com normalização L2 (**1.024** dimensões).
4. **Armazenamento (`VectorStore` + cache em disco):** índice em memória alinhando a tupla de `Chunk` à matriz de vetores, com cache SHA-256 gravado em `agente/.cache/` (1,7 MB para o índice do `bge-m3`).
5. **Recuperação (`retrieve`):** ranqueamento por similaridade do cosseno (`cosine_similarity`) com `top_k=3` e limiar mínimo de relevância (`min_score=0.10` no TF-IDF; `min_score=0.45` no `bge-m3`).
6. **Geração fundamentada / Abstenção (`generate_grounded_answer`):** delega a `generator_fn` / loop ReAct com LLM ou sintetiza de forma extrativa e determinística (`_build_extractive_answer`), citando apenas os documentos efetivamente utilizados ou emitindo abstenção explícita quando nenhum chunk supera `min_score`.

**Avaliação quantitativa (`.venv/bin/python -m agente.rag`, `top_k=3`):**
Foram avaliadas **10 consultas em inglês** (`Q01`–`Q10`), **6 consultas em português *cross-lingual*** (`PT01`–`PT06`) e **3 consultas fora do domínio** (`OOD01`–`OOD03`):

| Modelo | Dim | EN `Hit@3` | EN `Recall@3` | EN `Prec@3` | PT `Hit@3` | PT `Recall@3` | PT `Prec@3` | OOD Abst |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf (lexical 1-2g)` | 29320 | 1.0000 | 1.0000 | 0.9000 | 0.1667 | 0.1667 | 0.1667 | 1.0000 |
| `ollama:bge-m3 (dense)` | 1024 | 1.0000 | 0.9500 | 0.8333 | 1.0000 | 0.9167 | 0.7778 | 1.0000 |

Detalhamento das 16 consultas de domínio (`ollama:bge-m3` vs. `tfidf`):

| ID | Tema / Pergunta resumida | Esperado | Recuperado (`tfidf`) | TopScore (`tfidf`) | Recuperado (`bge-m3`) | TopScore (`bge-m3`) | `Hit@3` / `Rec@3` / `Prec@3` (`bge-m3`) |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| `Q01` | Census block group e 12º dígito FIPS | `doc4` | `doc4` | 0.4813 | `doc4,doc4` | 0.7672 | 1.0000 / 1.0000 / 1.0000 |
| `Q02` | Escassez habitacional CA e atrasos CEQA | `doc2` | `doc2,doc2` | 0.1485 | `doc5,doc2,doc2` | 0.6557 | 1.0000 / 1.0000 / 0.6667 |
| `Q03` | Hilber e Schöni (2022), zoneamento e Japão | `doc3` | `doc3,doc3,doc3` | 0.2186 | `doc3,doc3,doc3` | 0.5607 | 1.0000 / 1.0000 / 1.0000 |
| `Q04` | GSP da Califórnia em 2025 e maior setor GDP | `doc5` | `doc1,doc1,doc5` | 0.2242 | `doc5,doc1,doc5` | 0.7207 | 1.0000 / 1.0000 / 0.6667 |
| `Q05` | Maior empregador único e setor de saúde | `doc5` | `doc5` | 0.2627 | `doc5,doc1,doc1` | 0.7045 | 1.0000 / 1.0000 / 0.3333 |
| `Q06` | Direito à moradia (ICESCR) e caso Grootboom | `doc6` | `doc6,doc6,doc6` | 0.1547 | `doc6,doc6,doc6` | 0.6859 | 1.0000 / 1.0000 / 1.0000 |
| `Q07` | Rios do Vale Central e altitude de Mount Whitney | `doc1` | `doc1,doc7,doc1` | 0.2179 | `doc1,doc1,doc7` | 0.5725 | 1.0000 / 1.0000 / 0.6667 |
| `Q08` | Parques nacionais na CA e aeroportos no BART | `doc7` | `doc7,doc7,doc7` | 0.1452 | `doc7,doc7,doc7` | 0.6298 | 1.0000 / 1.0000 / 1.0000 |
| `Q09` | Zoneamento unifamiliar e resistência NIMBY | `doc2,doc3` | `doc3,doc3,doc2` | 0.1843 | `doc2,doc2,doc2` | 0.6584 | 1.0000 / 0.5000 / 1.0000 |
| `Q10` | Papel de Stanford na origem do Vale do Silício | `doc1,doc5` | `doc5,doc5,doc1` | 0.1915 | `doc5,doc5,doc1` | 0.7377 | 1.0000 / 1.0000 / 1.0000 |
| `PT01` | Menor unidade censitária nos EUA e população (PT) | `doc4` | `-` | 0.0000 | `doc4,doc4,doc1` | 0.5904 | 1.0000 / 1.0000 / 0.6667 |
| `PT02` | Falta de moradias CA, CEQA e oposição local (PT) | `doc2` | `doc2,doc2,doc2` | 0.1645 | `doc2,doc2,doc2` | 0.6465 | 1.0000 / 1.0000 / 1.0000 |
| `PT03` | Produto estadual bruto 2025 e maior empregador (PT) | `doc5` | `doc1,doc1,doc2` | 0.1121 | `doc5,doc1,doc1` | 0.6825 | 1.0000 / 1.0000 / 0.3333 |
| `PT04` | Componentes do direito à moradia adequada (PT) | `doc6` | `-` | 0.0000 | `doc6,doc6,doc6` | 0.6811 | 1.0000 / 1.0000 / 1.0000 |
| `PT05` | Rios do Vale Central e montanha mais alta (PT) | `doc1` | `-` | 0.0000 | `doc1,doc1,doc7` | 0.5579 | 1.0000 / 1.0000 / 0.6667 |
| `PT06` | Zoneamento restritivo e comparação entre países (PT) | `doc2,doc3` | `doc7` | 0.1037 | `doc2,doc2,doc2` | 0.5762 | 1.0000 / 0.5000 / 1.0000 |

Consultas fora do domínio (todas com `Abstained = Yes` em ambos os modelos):
- `OOD01` (*síntese química de aspirina / "organic lab"*): score bruto `0.0973` no TF-IDF e `0.3520` no `bge-m3`.
- `OOD02` (*self-attention de Transformers*): score bruto `0.0462` no TF-IDF e `0.3985` no `bge-m3`.
- `OOD03` (*receita de pastel de nata*): score bruto `0.0515` no TF-IDF e `0.3597` no `bge-m3`.

**Discussão — Busca Lexical (TF-IDF) vs. Similaridade Semântica (`bge-m3`):**
1. **Vocabulário exato vs. paráfrase/*cross-lingual*:** nas consultas em inglês com termos literais raros (`FIPS`, `CEQA`, `Hilber and Schoni`), o TF-IDF alcançou precisão superior (`0.9000` vs. `0.8333`) e recall máximo (`1.0000` vs. `0.9500`) porque coincide palavras exatas de alto IDF. Contudo, ao receber perguntas em **português** sobre documentos em **inglês**, o TF-IDF colapsou para **`PT Hit@3 = 0.1667`** (zerando `PT01`, `PT04`, `PT05` e errando `PT03`/`PT06`), enquanto o `bge-m3` manteve **`PT Hit@3 = 1.0000`** (`Recall@3 = 0.9167`) por projetar significados multilíngues no mesmo espaço vetorial denso de 1.024 dimensões.
2. **Ambiguidade lexical e margem de abstenção:** no TF-IDF, a palavra `"organic"` de `OOD01` (*"organic lab"*) produziu falso sinal lexical de **`0.0973`** contra `doc7` (*"organic restaurants" / "organic matter"*), deixando uma margem apertada até os scores em domínio (ponto mínimo `0.1152` no 3º lugar de `Q09` e `0.1452` no topo de `Q08`), exigindo corte em `min_score=0.10`. Já no `bge-m3`, o menor `TopScore` em domínio (`0.5579` em `PT05`) manteve folga de **`+0.1594`** sobre o maior ruído OOD (`0.3985` em `OOD02`), permitindo um corte robusto em `min_score=0.45`.
3. **Dispersão semântica em tópicos próximos:** em contrapartida, o `bge-m3` concentrou todo o Top-3 de `Q09`/`PT06` em `doc2` (reduzindo `Recall@3` para `0.5000` quando esperávamos `doc2` e `doc3`) e trouxe chunks gerais de economia de `doc1`/`doc5` juntos, mostrando que busca híbrida (lexical + densa) ou re-ranqueamento seria uma evolução natural.

---

### 4.3 Contrato das ferramentas e políticas de erro (`agente/tools.py`)
A classe `ToolRegistry` mantém uma lista de permissão estritamente fechada (*allowlist*), bloqueando qualquer execução de Python arbitrário (`eval`/`exec`), comandos de shell ou consultas livres a banco de dados (`UNKNOWN_OR_FORBIDDEN_TOOL`):

| Ferramenta | Parâmetros e tipos | Validações aplicadas | Retorno | Política de erro |
| :--- | :--- | :--- | :--- | :--- |
| `search_knowledge_base` | `query` (`string`, obrigatório); `top_k` (`integer`, opcional, padrão `3`) | `3 <= len(query) <= 500`; `1 <= top_k <= 10` (rejeita `bool`); `additionalProperties: false` | Chunks ranqueados, `score`, `doc_id`, URLs e `sufficient_evidence` | Rejeita payload/tipo inválido com `INVALID_TYPE`, `MISSING_ARGUMENTS`, `OUT_OF_RANGE` ou `UNEXPECTED_ARGUMENTS`; busca sem acertos retorna `ok=True` e `sufficient_evidence=False` |
| `predict_california_housing_price` | 8 `number` obrigatórios (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`) | Todos os 8 campos presentes, `additionalProperties: false`, rejeita `bool`/`str`/`NaN`/`Inf`, aplica limites do Censo da Califórnia (1990) e exige `AveBedrms <= AveRooms` | `predicted_med_house_val` (em US$ 100k), `predicted_usd_1990_estimate`, `validated_inputs` e *caveats* de 1990/agregação | Rejeita sem extrapolar com `MISSING_ARGUMENTS`, `UNEXPECTED_ARGUMENTS`, `INVALID_TYPE`, `NON_FINITE_NUMBER`, `OUT_OF_RANGE`, `INCONSISTENT_FEATURES` ou `RESOURCE_UNAVAILABLE` |
| `list_knowledge_sources` | Nenhum (`{}`) | `additionalProperties: false` | Metadados das 7 fontes (`doc_id`, título, URL, licença, idioma) | Retorna `UNEXPECTED_ARGUMENTS` se receber chaves extras; leitura somente local |

Limites numéricos documentados em `CALIFORNIA_FEATURE_SPECS` (envelopando os 20.640 registros reais do *dataset*): `MedInc [0.49, 15.01]`, `HouseAge [1.0, 52.0]`, `AveRooms [0.80, 142.0]`, `AveBedrms [0.30, 35.0]`, `Population [3.0, 35700.0]`, `AveOccup [0.65, 1245.0]`, `Latitude [32.50, 42.00]` e `Longitude [-124.40, -114.30]`.

Na execução de `.venv/bin/python -m agente.tools`:
- **Sucessos:** amostra em San Francisco retornou `MedHouseVal=3.1938` (`~$319,380.50` em dólares de 1990); busca RAG com `bge-m3` retornou `matches=2 ['doc5(0.7259)', 'doc2(0.7240)']`; catálogo listou `7` fontes (`doc1`–`doc7`).
- **Rejeições verificadas:** payload incompleto (`MISSING_ARGUMENTS`), `Latitude=-22.9` (`OUT_OF_RANGE`), `MedInc=True` (`INVALID_TYPE`), `Population=nan` (`NON_FINITE_NUMBER`), `AveBedrms=4.0 > AveRooms=3.0` (`INCONSISTENT_FEATURES`) e tentativa `execute_shell` (`UNKNOWN_OR_FORBIDDEN_TOOL`).

---

### 4.4 Execução ReAct observável, falhas e comparativo de LLMs locais
O módulo `agente/react_agent.py` registra exclusivamente sinais observáveis em `ReActTraceStep` (**decisão do agente**, **ferramenta**, **argumentos**, **resultado estruturado**, **próxima decisão** e **latências**), sem fabricar cadeias internas ocultas.

**Execução completa ao vivo (`gemma4:e2b` + `bge-m3` + RandomForest Q2 via MCP, `.venv/bin/python -m agente.react_agent`):**

1. **Caso 1 — Consulta conceitual em português (`Status: ANSWERED`, `2 passos`, `40864.9 ms`):**
   - `Passo 1`: `Decision=CALL_TOOL: search_knowledge_base` (`LLM=11070.3 ms`, `27 tok`, `45.2 tok/s`), argumentos `{"query": "por que faltam moradias na Califórnia"}` $\rightarrow$ `Outcome: ok=True, sufficient_evidence=True, matches=3 ['doc2(0.6065)', 'doc2(0.6038)', 'doc2(0.6035)']` (`Tool=15185.2 ms`) $\rightarrow$ `Next: CONTINUE_REACT_LOOP`.
   - `Passo 2`: `Decision=FINAL_ANSWER` (`LLM=14608.9 ms`, `385 tok`, `29.0 tok/s`) $\rightarrow$ `Next: DONE`. Respondeu em português explicando crescimento econômico vs. oferta nas áreas urbanas e costeiras, zoneamento unifamiliar, alto custo da terra, oposição NIMBY, abuso de leis ambientais e impacto em preços/pobreza (< 1/3 consegue pagar casa média), citando `[doc2] California housing shortage` e sua URL.
2. **Caso 2 — Previsão numérica explícita (`Status: ANSWERED`, `2 passos`, `7132.1 ms`):**
   - `Passo 1`: `Decision=CALL_TOOL: predict_california_housing_price` (`LLM=2137.1 ms`, `73 tok`, `52.0 tok/s`), argumentos com as 8 features da amostra em San Francisco $\rightarrow$ `Outcome: ok=True, predicted_med_house_val=3.1938 (~$319,380.50 1990 USD)` (`Tool=974.8 ms`) $\rightarrow$ `Next: CONTINUE_REACT_LOOP`.
   - `Passo 2`: `Decision=FINAL_ANSWER` (`LLM=4019.8 ms`, `109 tok`, `30.7 tok/s`) $\rightarrow$ informou **`$319.380,50` (estimativa de 1990)** destacando os dois avisos (estimativa agregada do bloco de grupo do censo e dados do Censo dos EUA de 1990 sem ajuste de inflação).
3. **Caso 3 — Pergunta fora do domínio (*aspirina*, `Status: ABSTAINED`, `1 passo`, `2459.3 ms`):**
   - `Passo 1`: `Decision=ABSTAIN_NO_EVIDENCE` (`LLM=2459.1 ms`, `55 tok`, `29.5 tok/s`) $\rightarrow$ recusou explicitamente responder receitas químicas por estar fora do escopo do domínio.
4. **Caso 4 — Argumentos fora dos limites (*Rio de Janeiro*: `Latitude=-22.90, Longitude=-43.17`, `Status: ERROR_HANDLED`, `2 passos`, `3880.8 ms`):**
   - `Passo 1`: `Decision=CALL_TOOL: predict_california_housing_price` (`LLM=1547.5 ms`, `71 tok`, `53.6 tok/s`) $\rightarrow$ `Outcome: ok=False -> ERROR [OUT_OF_RANGE]: Feature 'Latitude'=-22.9 is outside documented bounds [32.5, 42.0] (degrees north).` (`Tool=0.1 ms`) $\rightarrow$ `Next: HANDLE_TOOL_ERROR`.
   - `Passo 2`: `Decision=REPORT_TOOL_ERROR` (`LLM=2332.9 ms`, `66 tok`, `31.9 tok/s`) $\rightarrow$ comunicou em português o erro de limites `[32.5, 42.0]` sem extrapolar nenhuma previsão.

**Como falhas, respostas vazias e argumentos inválidos afetam o fluxo:**
- **Ferramenta com falha ou bloqueada (`ok=False`):** o `MCPServer` retorna `isError=True` e `structuredContent.error`, levando o agente à transição `HANDLE_TOOL_ERROR` $\rightarrow$ `REPORT_TOOL_ERROR`; a falha é registrada em `Observed Errors` e impede qualquer síntese numérica inventada. O loop também é protegido por `max_steps=5`.
- **Resposta vazia do RAG (`sufficient_evidence=False`):** direciona o fluxo para `HANDLE_EMPTY_RETRIEVAL` $\rightarrow$ `ABSTAIN_NO_EVIDENCE`, acionando a trava determinística do *harness* para recusar a resposta caso o LLM tente prosseguir sem evidência.
- **Argumentos inválidos / tentativa de resposta sem ferramentas:** erros de esquema rejeitam a chamada antes do modelo de ML rodar (`MISSING_ARGUMENTS` no Caso 3 offline; `OUT_OF_RANGE` no Caso 4 ao vivo; `INVALID_TYPE` nos testes com `llama3.2:3b`). Adicionalmente, se o LLM tentar responder a uma pergunta substantiva sem chamar ferramentas e sem se abster (como ocorreu no teste com modelos menores), o portão determinístico **`HARNESS_ENFORCE_RAG_CHECK`** intercepta a saída, consulta `search_knowledge_base` via MCP e bloqueia respostas fora do domínio (`BLOCK_UNGROUNDED_ANSWER`, validado no Cenário 4 *mock* em `3.0 ms` e no `qwen2.5:3b` ao vivo em `13.6 s`).

**Estudo experimental comparativo de modelos locais no Ollama (usado apenas na seleção do modelo):**

Durante a fase de testes, avaliamos **6 modelos locais** no Ollama (Hardware: NVIDIA GTX 1650 SUPER 4 GiB VRAM + 31 GiB RAM) para embasar a escolha técnica do agente. Os cinco demais modelos foram testados apenas nesse comparativo experimental e **não integram a configuração final** (que utiliza exclusivamente o **`gemma4:e2b`**, sem *fallback* para outros LLMs). Nos três candidatos submetidos ao *benchmark* instrumentado com medição nativa de vazão (`eval_count / eval_duration`, com `think=False` nos híbridos `qwen3.5:2b` e `gemma4:e2b`), obtiveram-se:

| Modelo local | Params / Quant | Gen `tok/s` (Efetivo) | Tokens gerados / Tempo LLM | Placar (4 casos) | Principais observações no domínio |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`gemma4:e2b`** *(padrão)* | `4.6B` / `Q4_K_M` (4.6 GB) | **26.79 tok/s** (`15.86`) | `797` tok / `50.26 s` | **4/4** | **Melhor equilíbrio geral:** 2,5x mais rápido que `gemma4:e4b`, preciso nas 8 features, enxuto em tokens e fiel às citações em PT |
| **`qwen3.5:2b`** | `1.9B` / `Q8_0` (2.7 GB) | **19.67 tok/s** (`16.49`) | `1299` tok / `78.77 s` | **4/4** | Excelente alternativa leve (exige `think=False`): superou muito a família `qwen2.5`, detalhou `doc2` e acertou todas as 8 features; apenas mais verboso e com leve imprecisão sobre "áreas rurais" em `doc2` |
| **`gemma4:e4b`** *(ex-`latest`)* | `7.5B` / `Q4_K_M` (6.6 GB) | — | `~151.8 s` total | **4/4** | Mesma precisão do `e2b`, porém maior latência pelo *spill* parcial dos 6,6 GB além dos 4 GB de VRAM |
| **`llama3.2:3b`** | `3.2B` / `Q4_K_M` (2.0 GB) | **29.50 tok/s** (`17.23`) | `929` tok / `53.90 s` | **0/4** | **Mais rápido em `tok/s`, porém reprovado:** emitiu argumentos numéricos como strings truncadas (`"top_k": "3"`, `"MedInc": "5"`, `"Latitude": "37"`), falhando em `INVALID_TYPE`, e no Caso 1 alucinou fontes inexistentes (`census2020`, `nytimes2022`) |
| **`qwen2.5:3b`** | `3.1B` / `Q4_K_M` (1.9 GB) | — | `80.2 s` total | **1/4** | Omitiu `AveOccup=2.7` nos Casos 2 e 4 (`MISSING_ARGUMENTS`) e confundiu a escassez de moradias com a Corrida do Ouro de 1848 (`doc5`); salvo no Caso 3 apenas por `HARNESS_ENFORCE_RAG_CHECK` |
| **`qwen2.5:1.5b`** | `1.5B` / `Q4_K_M` (986 MB) | — | `88.1 s` total | **1/4** | Errou escala monetária (`"3.1938 milhões"` em vez de `$319,380.50`), omitiu explicação no Caso 1 e respondeu receita de aspirina antes da criação do portão determinístico |

Os experimentos comprovam dois princípios centrais que justificaram adotar exclusivamente o **`gemma4:e2b`** no sistema final: **(1)** velocidade bruta (`tok/s`) não garante confiabilidade agêntica — o `llama3.2:3b` atingiu `29.50 tok/s`, mas violou os contratos tipados de JSON e inventou citações; e **(2)** modelos híbridos com *reasoning* (`gemma4`) exigem configuração explícita de `think=False` no *harness* e validação estrita no `ToolRegistry` + `HARNESS_ENFORCE_RAG_CHECK`, destacando o **`gemma4:e2b`** como a opção mais equilibrada para operar localmente em GPU de 4 GB de VRAM.

---

### 4.5 Exposição via Model Context Protocol (MCP) (`agente/mcp.py`)
A arquitetura separa explicitamente os três papéis do protocolo JSON-RPC 2.0 (`protocolVersion: "2024-11-05"`):
- **Host (`MCPHostSession` / `CaliforniaAgentHost`):** gerencia o ciclo ReAct (`ReActAgent`), políticas de segurança e o ciclo de vida do cliente MCP.
- **MCP Client (`MCPClient` sobre `InProcessMCPTransport`):** negocia `initialize`, descobre esquemas com `tools/list` e despacha chamadas `tools/call` mantendo o histórico serializado de requisições/respostas.
- **MCP Server (`MCPServer`, `california-housing-mcp v1.0.0`):** expõe o `ToolRegistry` apenas via endpoints JSON-RPC (`initialize`, `tools/list`, `tools/call`), suportando transporte em memória e servidor `--stdio` (`serve_stdio`).

**Metadados reais capturados em `tools/list` (`.venv/bin/python -m agente.mcp`):**

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/list",
  "params": {}
}
```

Trecho da resposta para `predict_california_housing_price`:

```json
{
  "tools": [
    {
      "name": "predict_california_housing_price",
      "description": "Predict median house value ($100,000 units, 1990 Census scale) for a California census block group using the trained Q2 RandomForest regressor.",
      "inputSchema": {
        "type": "object",
        "additionalProperties": false,
        "required": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"],
        "properties": {
          "MedInc": { "type": "number", "minimum": 0.49, "maximum": 15.01 },
          "HouseAge": { "type": "number", "minimum": 1.0, "maximum": 52.0 },
          "AveRooms": { "type": "number", "minimum": 0.8, "maximum": 142.0 },
          "AveBedrms": { "type": "number", "minimum": 0.3, "maximum": 35.0 },
          "Population": { "type": "number", "minimum": 3.0, "maximum": 35700.0 },
          "AveOccup": { "type": "number", "minimum": 0.65, "maximum": 1245.0 },
          "Latitude": { "type": "number", "minimum": 32.5, "maximum": 42.0 },
          "Longitude": { "type": "number", "minimum": -124.4, "maximum": -114.3 }
        }
      }
    }
  ]
}
```

**Chamada real `tools/call` válida (`isError: false`) e rejeitada (`isError: true`):**

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "predict_california_housing_price",
    "arguments": {
      "MedInc": 5.2, "HouseAge": 28.0, "AveRooms": 6.1, "AveBedrms": 1.1,
      "Population": 1150.0, "AveOccup": 2.7, "Latitude": 37.77, "Longitude": -122.42
    }
  }
}
```

Resposta válida (`id: 3`, resumindo apenas `structuredContent` idêntico ao bloco `content[0].text`):

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "structuredContent": {
      "ok": true,
      "tool": "predict_california_housing_price",
      "result": {
        "predicted_med_house_val": 3.1938,
        "predicted_usd_1990_estimate": 319380.5,
        "model_type": "RandomForestRegressor",
        "caveats": [
          "Aggregate census block-group estimate, not an individual property appraisal.",
          "Trained on 1990 US Census data; prices are not adjusted for current inflation."
        ]
      },
      "error": null
    },
    "isError": false
  }
}
```

Chamada inválida (`id: 4`, omitindo 6 variáveis e enviando `Latitude: 10.0`) retornando `isError: true`:

```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "result": {
    "structuredContent": {
      "ok": false,
      "tool": "predict_california_housing_price",
      "result": null,
      "error": {
        "code": "MISSING_ARGUMENTS",
        "message": "Missing required feature(s): HouseAge, AveRooms, AveBedrms, Population, AveOccup, Longitude.",
        "details": {
          "missing": ["HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Longitude"]
        }
      }
    },
    "isError": true
  }
}
```

---

## Q5 – LangGraph, Push-Pull, Testes e Guardrails

> *[A preencher após implementação da Q5]*

---

## Q6 – Observabilidade, Avaliação e Síntese Final

> *[A preencher após implementação da Q6]*
