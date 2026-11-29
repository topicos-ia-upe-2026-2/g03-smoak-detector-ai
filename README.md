# Smoak Detector AI — dados, treinamento e aplicação local

Este repositório reúne a preparação dos dados, os experimentos com YOLOv7 e a aplicação web local para análise de imagens com possíveis indícios de fumaça e fogo.

## Estado da entrega E3

A E3 consolidou o projeto como um protótipo local utilizável e ampliou o
treinamento para toda a partição de treino do D-Fire. O escopo final compara
conceitualmente duas estratégias do YOLOv7:

- **Modelo A:** dez épocas com `freeze=50`, preservado como modelo da aplicação;
- **Modelo B:** dez épocas com `freeze=0` e `seed=42`, treinado e preservado no
  Google Drive;
- **Modelo C gradual:** retirado do escopo desta entrega para concentrar o
  orçamento computacional na comparação A × B.

O treinamento do Modelo B terminou e gerou `best.pt` e `last.pt`. A validação
comparativa final A × B não foi concluída porque o Colab bloqueou novas conexões
com GPU após o consumo da cota. Portanto, esta entrega **não declara um modelo
vencedor** e não apresenta números de validação ou teste que não tenham sido
medidos. O checkpoint A continua na aplicação por ser o último modelo com
comportamento funcional verificado na demonstração local.

### Entregas concluídas na E3

- aplicação Gradio local para imagens JPG e PNG;
- limiar de confiança ajustável entre `0,10` e `0,90`;
- caixas, classes e confianças desenhadas sobre a imagem;
- alertas separados para fumaça, fogo, ambos ou nenhuma indicação;
- exportação da imagem anotada e de um CSV, sem histórico automático;
- fallback de inferência entre GPU e CPU;
- auditoria ampliada de rótulos, IDs e duplicatas entre partições;
- geração de manifesto SHA-256 e exemplos anotados por categoria;
- avaliação por presença na imagem implementada para uso quando houver recurso
  computacional disponível;
- notebook reproduzível e retomável para os experimentos A e B;
- **18 testes automatizados aprovados** para aplicação, auditoria e métricas.

### Limitações registradas

- a equivalência dos IDs do espelho Kaggle com as listas oficiais ainda precisa
  ser concluída;
- a comparação formal A × B na validação completa permanece pendente;
- o conjunto de teste não foi reutilizado para escolher o modelo;
- FireNet, SmokeNet e segmentação U-Net permanecem como extensões futuras;
- o sistema é acadêmico e não substitui sensores ou protocolos de emergência.

O protocolo detalhado está em
[`docs/e3_experimentos.md`](docs/e3_experimentos.md), o registro cronológico em
[`docs/experimentos.md`](docs/experimentos.md) e um roteiro para apresentação em
[`docs/apresentacao_e3.md`](docs/apresentacao_e3.md).

## Aplicação local — E3

A aplicação Gradio recebe uma imagem JPG ou PNG, executa o checkpoint adaptado, desenha as caixas detectadas e apresenta um alerta para revisão humana. Também exibe a confiança, as coordenadas, a latência e permite baixar a imagem anotada e o CSV da análise atual. Nenhum histórico é mantido.

### Pré-requisitos

- Python 3.12 recomendado. Evite o Python 3.14 por enquanto, pois o Gradio ainda
  apresenta incompatibilidade nessa versão;
- Git;
- checkpoint em `weights/smoak_detector_best.pt`;
- GPU NVIDIA opcional. A aplicação possui fallback para CPU.

O checkpoint e a cópia local do YOLOv7 são ignorados pelo Git. Não envie pesos grandes diretamente para o repositório.

### Instalação no Windows

Crie e ative um ambiente virtual:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Instale `torch` e `torchvision` usando o comando indicado pelo [seletor oficial do PyTorch](https://pytorch.org/get-started/locally/), escolhendo Windows, Pip e a opção CUDA compatível. Para testar somente em CPU, use a opção CPU do seletor.

Depois instale as dependências e prepare o YOLOv7:

```powershell
python -m pip install -r requirements-app.txt
python scripts/setup_yolov7.py
```

O script fixa o YOLOv7 no commit `a207844b1ce82d204ab36d87d496728d3d2348e7`, usado no treinamento.

### Execução

```powershell
python app.py
```

O navegador abrirá a interface local. Envie uma imagem, ajuste o limiar entre `0,10` e `0,90` e clique em **Analisar imagem**.

### Testes rápidos

```powershell
python -m unittest discover -s tests -v
```

### Limitações de uso

Este é um protótipo acadêmico de apoio à triagem visual. Uma detecção representa apenas um indício e deve ser revisada por uma pessoa. A aplicação não substitui sensores certificados, equipes de emergência ou protocolos de segurança e não realiza acionamentos automáticos.

## Estrutura atual do projeto

```text
smoak-detector-ia/
├── app.py                            # interface local em Gradio
├── data/
│   └── README.md                    # origem, licença e organização do D-Fire
├── docs/
│   ├── decisoes.md                  # decisões técnicas do projeto
│   ├── e2_dados_baseline.md         # protocolo reproduzível da E2
│   ├── e3_experimentos.md            # protocolo controlado da E3
│   ├── apresentacao_e3.md            # roteiro e limites da apresentação
│   ├── experimentos.md              # métricas, tempos e obstáculos
│   └── relatorio.md                 # conteúdo-fonte do relatório da entrega
├── notebooks/
│   ├── e2_dados_baseline.ipynb      # execução inicial no Google Colab
│   ├── e3_treinamento_completo.ipynb # treinamento completo e retomável
│   └── e3_experimentos_controlados.ipynb # auditoria, comparação e teste final
├── output/
│   └── pdf/
│       └── relatorio_e2_smoak_detector.pdf
├── src/
│   ├── alert_service.py             # estados e mensagens de alerta
│   ├── detector.py                  # carregamento e inferência YOLOv7
│   ├── domain.py                    # tipos de detecção e resultado
│   ├── image_processing.py          # anotação e exportação CSV
│   ├── yolov7_compat/
│   │   └── sitecustomize.py         # compatibilidade com o Colab atual
│   ├── clean_dfire.py               # limpeza das anotações
│   ├── create_dfire_subset.py       # seleção estratificada de 3.000 imagens
│   ├── evaluate_image_level.py      # presença e falsos alertas por imagem
│   ├── prepare_dfire.py             # auditoria e geração do dfire.yaml
│   └── run_baseline.py              # baseline, fine-tuning e avaliação
├── CONTRIBUTING.md
├── requirements-app.txt             # dependências da aplicação local
├── requirements.txt                 # dependências diretas do projeto
├── requirements-colab.txt           # dependências adicionais de treinamento
└── README.md                         # instruções e resumo do projeto
```

Imagens do dataset, pesos e checkpoints não aparecem nessa árvore porque permanecem fora do Git. Eles são obtidos ou gerados durante a execução no Colab.

O pipeline foi executado no Google Colab com GPU Tesla T4. Foram usadas **3.000 imagens de treino**, 3.099 de validação e 4.306 de teste. O baseline congelado obteve **mAP@0.5 de 0,322** e o fine-tuning inicial obteve **0,204**. Esses valores são resultados medidos de uma execução curta de 3 épocas e não representam o treinamento final do projeto.

## Base herdada da E2

- pipeline reproduzível de limpeza, auditoria e preparação do D-Fire;
- registro da origem, estrutura e limitações dos dados;
- seleção estratificada e determinística de 3.000 imagens de treino;
- baseline YOLOv7 com parte da rede congelada;
- fine-tuning inicial com todas as camadas liberadas;
- avaliação nas mesmas partições e condições;
- métricas, tempos, limitações e plano de correção para a próxima etapa;
- notebook pronto para execução no Google Colab;
- relatório resumido em PDF.

## Dados

Foi utilizado o conjunto **D-Fire**, com duas classes: fumaça e fogo. A execução testada obteve os arquivos pelo espelho Kaggle indicado pelo fornecedor do dataset. A equivalência exata das partições desse espelho com as listas oficiais ainda precisa ser confirmada.

A auditoria inicial encontrou:

| Indicador | Resultado |
|---|---:|
| Imagens nas três partições | 21.527 |
| Caixas inválidas | 397 |
| Caixas que ultrapassavam os limites | 379 |
| Caixas com área zero | 18 |

A limpeza preservou os arquivos originais e criou uma cópia derivada. As 379 caixas foram recortadas aos limites e as 18 caixas sem área foram removidas. A auditoria final terminou sem erros, com **26.539 caixas válidas**: 11.854 de fumaça e 14.685 de fogo.

Para a execução inicial foi criado um subconjunto de treino com `seed=42` e estratificação por presença de classes:

| Categoria da imagem | Quantidade | Participação no treino |
|---|---:|---:|
| Sem ocorrência | 1.372 | 45,7% |
| Somente fumaça | 815 | 27,2% |
| Somente fogo | 163 | 5,4% |
| Fumaça e fogo | 650 | 21,7% |
| **Total** | **3.000** | **100%** |

A validação completa, com 3.099 imagens, e o teste completo, com 4.306 imagens, foram preservados nas duas execuções.

## Baseline

O baseline permite comparar a primeira adaptação com uma referência nas mesmas condições. A configuração utilizada foi:

| Parâmetro | Valor |
|---|---|
| Modelo | YOLOv7 P5 |
| Pesos iniciais | `yolov7_training.pt` oficial |
| Commit do YOLOv7 | `a207844b1ce82d204ab36d87d496728d3d2348e7` |
| Classes | Fumaça e fogo |
| Camadas congeladas | 50 (`freeze=50`) |
| Imagens de treino | 3.000 |
| Épocas | 3 |
| Resolução | 640 × 640 px |
| Batch | 8 |
| Hiperparâmetros | `hyp.scratch.custom.yaml` |
| Avaliação | Teste preservado com 4.306 imagens |

Resultados do baseline no teste:

| Métrica | Resultado |
|---|---:|
| Precisão | **0,399** |
| Recall | **0,378** |
| mAP@0.5 geral | **0,322** |
| mAP@0.5:0.95 geral | **0,128** |
| mAP@0.5 de fumaça | **0,371** |
| mAP@0.5 de fogo | **0,273** |
| Tempo de treino | **620,4 s** |
| Tempo de teste | **96,3 s** |

## Fine-tuning inicial

O fine-tuning da E2 foi propositalmente curto. Seu objetivo foi comprovar o funcionamento completo do método, e não obter o melhor modelo possível.

A execução manteve os mesmos dados, pesos, resolução, batch, hiperparâmetros e avaliação do baseline, mas liberou todas as camadas (`freeze=0`). O treinamento gerou o checkpoint `best.pt` e concluiu a avaliação com código de saída 0.

Resultados do fine-tuning inicial no teste:

| Métrica | Resultado |
|---|---:|
| Precisão | **0,317** |
| Recall | **0,284** |
| mAP@0.5 geral | **0,204** |
| mAP@0.5:0.95 geral | **0,0694** |
| mAP@0.5 de fumaça | **0,226** |
| mAP@0.5 de fogo | **0,183** |
| Tempo de treino | **771,5 s** |
| Tempo de teste | **88,9 s** |

## Resultados e obstáculos

O pipeline completo foi validado: aquisição, limpeza, auditoria, seleção das 3.000 imagens, treinamento, validação, geração do `best.pt` e teste foram concluídos na Tesla T4.

| Métrica | Baseline | Fine-tuning inicial | Variação |
|---|---:|---:|---:|
| Precisão | 0,399 | 0,317 | -0,082 |
| Recall | 0,378 | 0,284 | -0,094 |
| mAP@0.5 | 0,322 | 0,204 | -0,118 |
| mAP@0.5:0.95 | 0,128 | 0,0694 | -0,0586 |
| Tempo de treino | 620,4 s | 771,5 s | +24,4% |

O fine-tuning inicial ficou abaixo do baseline. Isso não foi tratado como falha de execução. A hipótese registrada é que liberar toda a rede por apenas 3 épocas, usando aquecimento e hiperparâmetros voltados a treinos mais longos, não deu tempo para o modelo estabilizar.

Obstáculos ainda abertos:

- confirmar as partições do espelho Kaggle contra as listas oficiais do D-Fire;
- concluir a confirmação visual da correspondência numérica entre IDs e classes;
- ajustar taxa de aprendizado e aquecimento para transferência curta;
- experimentar liberação gradual de camadas;
- treinar por mais épocas com seleção pela validação e early stopping;
- repetir o experimento com mais seeds;
- analisar falsos positivos, falsos negativos e falsos alertas em imagens negativas.

## Como executar no Google Colab

Para reproduzir a E3, use
[`notebooks/e3_experimentos_controlados.ipynb`](notebooks/e3_experimentos_controlados.ipynb).
O notebook contém células alternativas de início e retomada; não use
**Executar tudo**. Para reproduzir especificamente os resultados históricos da
E2, use [`notebooks/e2_dados_baseline.ipynb`](notebooks/e2_dados_baseline.ipynb).

1. Abra o notebook desejado no Google Colab.
2. Selecione um ambiente com GPU em **Runtime > Change runtime type > GPU**.
3. Execute as células na ordem. O notebook clona o YOLOv7, fixa o commit usado na E2, instala as dependências, prepara os dados e chama os scripts versionados neste repositório.
4. Copie os artefatos desejados para armazenamento persistente antes de encerrar a sessão, pois `/content` é temporário.

As dependências diretas dos scripts estão em [`requirements.txt`](requirements.txt). As dependências adicionais de treinamento estão em [`requirements-colab.txt`](requirements-colab.txt). Torch, torchvision, NumPy e Protobuf são mantidos nas versões fornecidas pelo Colab para preservar a compatibilidade entre Python, CUDA e GPU.

## Onde encontrar cada parte da E2

- **Dados, origem, licença e estrutura:** [`data/README.md`](data/README.md)
- **Limpeza das anotações:** [`src/clean_dfire.py`](src/clean_dfire.py)
- **Auditoria e geração do `dfire.yaml`:** [`src/prepare_dfire.py`](src/prepare_dfire.py)
- **Seleção estratificada das 3.000 imagens:** [`src/create_dfire_subset.py`](src/create_dfire_subset.py)
- **Baseline e fine-tuning inicial:** [`src/run_baseline.py`](src/run_baseline.py)
- **Compatibilidade com o Colab atual:** [`src/yolov7_compat/sitecustomize.py`](src/yolov7_compat/sitecustomize.py)
- **Notebook de execução:** [`notebooks/e2_dados_baseline.ipynb`](notebooks/e2_dados_baseline.ipynb)
- **Experimentos controlados da E3:** [`notebooks/e3_experimentos_controlados.ipynb`](notebooks/e3_experimentos_controlados.ipynb)
- **Protocolo da E3:** [`docs/e3_experimentos.md`](docs/e3_experimentos.md)
- **Protocolo de dados e avaliação:** [`docs/e2_dados_baseline.md`](docs/e2_dados_baseline.md)
- **Métricas e registro das execuções:** [`docs/experimentos.md`](docs/experimentos.md)
- **Relatório resumido:** [`output/pdf/relatorio_e2_smoak_detector.pdf`](output/pdf/relatorio_e2_smoak_detector.pdf)

## Observação sobre arquivos grandes

As imagens do D-Fire, os pesos oficiais e os checkpoints gerados não são versionados no Git por causa do tamanho e das condições de redistribuição. O notebook registra os caminhos dos artefatos temporários e todo o código necessário para reproduzi-los permanece nesta branch.
