# Trabalho Final — Redes Neurais
# Área: Processamento de Linguagem Natural (PLN) Dataset: IMDB Dataset of 50K Movie Reviews (Kaggle) Arquitetura: Transformer (encoder) pré-treinado — DistilBERT — com fine-tuning Baseline: TF-IDF + Regressão Logística
# Classificação de Sentimento em Resenhas de Filmes com Transformers (DistilBERT)

## Integrantes

| Nome | Matrícula/RA |
|---|---|
| [Guilherme Santos Laurentino] | [01717900] |

**Turma:** [Noite 6º]
**Data:** 02/12/2026

## Descrição

O projeto classifica resenhas de filmes em inglês como **positivas** ou **negativas** (classificação binária). A aplicação é a análise automática de opinião de clientes, que permite acompanhar a satisfação em larga escala sem ler cada texto.

Fiz o *fine-tuning* do **DistilBERT**, um Transformer encoder pré-treinado, e comparei o resultado com uma **baseline** clássica (TF-IDF + Regressão Logística).

- **Entrada:** texto de uma resenha (inglês)
- **Saída:** `positivo` ou `negativo`, com a confiança do modelo

## Dados

- **Conjunto:** [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Kaggle)
- **Tamanho original:** 50.000 resenhas, 25 mil positivas e 25 mil negativas
- **Formato:** CSV com as colunas `review` (texto) e `sentiment`
- **Usado no projeto:** subamostra balanceada de 10.000 resenhas
- **Divisão estratificada:** 7.000 treino / 1.500 validação / 1.500 teste (70/15/15)

O download é feito pelo próprio notebook com a biblioteca `kagglehub`, sem necessidade de chave de API.

## Ferramentas

- Python 3, Google Colab (GPU T4 recomendada)
- PyTorch e Hugging Face Transformers (modelo `distilbert-base-uncased`, `Trainer`)
- Hugging Face Datasets
- scikit-learn (TF-IDF, Regressão Logística, métricas)
- pandas, NumPy, matplotlib, seaborn
- kagglehub (download do dataset)

## Etapas

1. **Definição do problema** e da aplicação.
2. **Análise e preparação dos dados:** remoção de tags HTML e espaços extras, subamostra balanceada e divisão treino/validação/teste. O vetorizador TF-IDF é ajustado só com o treino para evitar vazamento de dados.
3. **Baseline:** TF-IDF (palavras e bigramas, 50 mil atributos) + Regressão Logística.
4. **Representação dos dados:** tokenização WordPiece (máximo de 256 tokens), IDs, embeddings de 768 dimensões com embedding posicional e *attention mask*.
5. **Arquitetura:** DistilBERT (6 camadas de encoder, 12 cabeças de atenção, 67 milhões de parâmetros) com cabeça de classificação (linear + ReLU + linear → 2 saídas).
6. **Funções:** GELU no encoder, ReLU na cabeça, softmax na saída, entropia cruzada como perda e AdamW como otimizador (taxa de aprendizado 2e-5, weight decay 0,01, warmup de 50 passos).
7. **Treinamento:** 2 épocas, lote de 16, cerca de 2 minutos em GPU. O melhor checkpoint é escolhido pelo F1 na validação.
8. **Avaliação** no conjunto de teste e **comparação** com a baseline.
9. **Análise de acertos, erros e limitações**, e demonstração interativa.

## Resultados

Conjunto de teste (1.500 resenhas):

| Modelo | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|
| Baseline (TF-IDF + Regressão Logística) | 0,8767 | 0,8693 | 0,8867 | 0,8779 |
| DistilBERT (fine-tuning) | 0,9013 | 0,9046 | 0,8973 | 0,9009 |

- O DistilBERT superou a baseline em **+2,30 pontos percentuais de F1**.
- O Transformer acertou 120 resenhas que a baseline errou. Os modelos erram em casos diferentes.
- Numa execução anterior, com menos recursos (4 mil amostras, 128 tokens, 1 época, CPU), o DistilBERT teve F1 de 0,855 e perdeu da baseline (0,883). O resultado depende de dados, tamanho do texto e treino.

**Erros típicos:** textos ambíguos (elogios e crítica na mesma resenha) e negação, como em *"It is not bad at all"*.

## Limitações

- Modelo e dados apenas em inglês e apenas sobre filmes.
- Usamos 10 mil das 50 mil resenhas e cortamos os textos em 256 tokens.
- Resenhas duplicadas e rótulos ruidosos não foram verificados.
- Resultados vêm de uma única execução (uma semente).
- Possíveis vieses herdados do pré-treino e do perfil dos autores das resenhas.
- Protótipo educacional, não pronto para uso comercial.

## Instruções de execução

1. Abra o notebook `Trabalho_Final_Transformers_Sentimento.ipynb` no [Google Colab]([https://colab.research.google.com](https://colab.research.google.com/drive/1E5Z4FcHujxUe2c680EIxfLYVA6zHUrsO?usp=sharing)) (*Arquivo → Fazer upload de notebook*).
2. Ative a GPU: *Ambiente de execução → Alterar tipo de ambiente de execução → GPU (T4)*.
3. Execute tudo: *Ambiente de execução → Executar tudo*. O notebook instala as dependências, baixa o dataset e treina o modelo (cerca de 2 a 3 minutos com GPU).
4. Na última célula, digite uma resenha em inglês para ver a previsão do DistilBERT e da baseline. Digite `sair` para encerrar.

Para rodar sem GPU, reduza `N_AMOSTRA` (por exemplo 4000), `MAX_LEN` (128) e `num_train_epochs` (1). O treino fica bem mais lento e o resultado, pior.

## Declaração de uso de inteligência artificial

Usei o assistente **Claude (Anthropic)** como apoio na estruturação do projeto.

## Referências

- Vaswani et al. (2017). *Attention Is All You Need*.
- Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*.
- Sanh et al. (2019). *DistilBERT, a distilled version of BERT*.
- Maas et al. (2011). *Learning Word Vectors for Sentiment Analysis*.
