# Relatório completo do projeto — Smoak Detector AI

**Projeto:** Smoak Detector AI  
**Área:** visão computacional aplicada à detecção de fumaça e fogo  
**Modelo principal:** YOLOv7 P5  
**Conjunto de dados:** D-Fire  
**Entrega consolidada:** E4  
**Branch analisada:** `delivery-e4`  
**Commit analisado:** `d382e40`  
**Data da consolidação:** 7 de dezembro de 2026

---

## 1. Resumo executivo

O Smoak Detector AI é um protótipo acadêmico de visão computacional que localiza indícios visuais de **fumaça** e **fogo** em imagens. A solução utiliza o YOLOv7 para produzir caixas delimitadoras, classe e confiança de cada detecção e oferece uma aplicação web local em Gradio para demonstração e triagem visual assistida.

O projeto implementou um fluxo completo, desde a preparação dos dados até o uso do modelo:

1. auditoria e limpeza do dataset D-Fire;
2. seleção estratificada e reproduzível de subconjuntos;
3. treinamento e comparação de configurações do YOLOv7;
4. avaliação de localização por caixas e de presença por imagem;
5. escolha e publicação do melhor modelo;
6. aplicação web com alertas, visualização e exportação de resultados;
7. gerenciamento seguro dos checkpoints por manifesto e SHA-256;
8. geração reproduzível de painéis de acertos e erros;
9. preservação de logs, métricas e evidências experimentais;
10. testes automatizados dos principais componentes de domínio e infraestrutura.

Na comparação final, o **Modelo A**, treinado por 10 épocas com as primeiras 50 camadas congeladas, superou o **Modelo B**, treinado por 10 épocas sem congelamento, tanto nas métricas de presença por imagem quanto nas métricas de localização. Por esse motivo, o Modelo A permanece integrado à aplicação.

O sistema deve ser entendido como um **apoio experimental à triagem visual**. Ele não substitui sensores certificados, equipes de emergência, brigadistas nem protocolos de segurança.

---

## 2. Problema e objetivo

### 2.1 Problema abordado

**Cliente e beneficiário.** O Núcleo Verde é o cliente fictício definido para representar uma organização que precisa examinar imagens de ambientes sujeitos a incêndios. O usuário previsto é a pessoa responsável pela triagem dessas imagens; o benefício esperado é destacar possíveis sinais de fumaça ou fogo para revisão humana.

**Processo atual no cenário proposto.** Sem uma ferramenta de apoio, essa pessoa precisaria observar as imagens e decidir quais merecem atenção. Essa descrição é uma hipótese de uso do projeto, não o resultado de entrevista ou observação de uma organização real.

**Uso do protótipo.** O usuário envia uma imagem JPG ou PNG pela aplicação local, aciona a análise e recebe a imagem anotada, as classes detectadas, as confianças, um alerta e a possibilidade de exportar os resultados. O protótipo ajuda na triagem; a decisão e o encaminhamento continuam sob responsabilidade humana. Não há integração demonstrada com câmeras ao vivo nem validação operacional com o Núcleo Verde.

A identificação precoce de fumaça e fogo pode auxiliar o monitoramento de florestas, áreas rurais, instalações e outros ambientes sujeitos a incêndios. A inspeção humana contínua de imagens é custosa e sujeita a atrasos, enquanto sistemas automatizados podem destacar cenas que merecem revisão prioritária.

O desafio técnico consiste em distinguir fumaça e fogo de elementos visualmente semelhantes, como:

- nuvens e neblina;
- brilho solar e reflexos;
- iluminação noturna;
- regiões claras ou avermelhadas da cena;
- fumaça fina ou distante;
- focos de fogo muito pequenos.

### 2.2 Objetivo geral

Desenvolver e avaliar um detector de fumaça e fogo baseado em YOLOv7 e disponibilizá-lo por meio de uma interface local simples, explicável e orientada à revisão humana.

### 2.3 Objetivos específicos implementados

- preparar e auditar o D-Fire no formato esperado pelo YOLO;
- corrigir rótulos inválidos de forma rastreável;
- treinar configurações comparáveis do YOLOv7;
- medir localização de objetos e presença das classes na imagem;
- controlar o uso de validação e teste para reduzir vazamento de informação;
- disponibilizar o checkpoint selecionado com verificação de integridade;
- apresentar caixas, classes, confiança, alertas e latência na interface;
- exportar imagem anotada e CSV;
- analisar qualitativamente falsos positivos e falsos negativos;
- documentar limitações e lacunas de evidência sem fabricar resultados.

---

## 3. Escopo e evolução das entregas

### 3.1 E1 — definição do projeto

**Artigo-base e relação com a implementação.** Wang, Bochkovskiy e Liao apresentam o método de detecção de objetos no artigo *YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors* (CVPR, 2023). Um detector informa a classe encontrada e a posição aproximada do objeto por meio de uma caixa; isso corresponde à necessidade de mostrar onde há possíveis sinais de fumaça e fogo.

O grupo utilizou a implementação YOLOv7 P5 e partiu de pesos pré-treinados (`yolov7_training.pt`). Em seguida, adaptou o detector às classes `fire` e `smoke` com imagens do D-Fire. A correspondência com o artigo está na família de modelo e no método de detecção utilizado. O grupo não reimplementou a arquitetura nem reproduziu os experimentos do artigo; os resultados publicados pelos autores não são métricas medidas neste projeto.

A etapa inicial definiu a detecção de fumaça e fogo como problema de visão computacional, adotou a família YOLO como base e organizou o repositório acadêmico. Os materiais de proposta e fundamentação científica permanecem no diretório acadêmico que contém o repositório.

### 3.2 E2 — dados, baseline e primeira adaptação

Na E2 foram implementados e exercitados:

- aquisição do D-Fire por espelho Kaggle;
- auditoria das imagens e anotações;
- limpeza das caixas inválidas;
- seleção estratificada de 3.000 imagens de treino com `seed=42`;
- baseline YOLOv7 com `freeze=50`;
- fine-tuning inicial com `freeze=0`;
- validação e teste completos;
- registro do ambiente e dos tempos de treinamento.

As duas configurações foram treinadas por apenas 3 épocas na E2. O baseline congelado obteve resultado superior ao ajuste completo nesse horizonte curto, motivando experimentos mais longos na E3.

### 3.3 E3 — aplicação e experimentos controlados

A E3 ampliou o treinamento para o conjunto completo e 10 épocas, implementou a aplicação Gradio e estruturou a comparação entre:

- **Modelo A:** `freeze=50`, 10 épocas;
- **Modelo B:** `freeze=0`, 10 épocas, `seed=42`;
- **Modelo C gradual:** planejado, mas retirado do escopo.

Também foram implementadas métricas por imagem, escolha de limiar por F1 na validação, scripts de avaliação reproduzível e persistência de checkpoints no Google Drive.

### 3.4 E4 — correções, evidências e análise de falhas

A E4 concluiu ou consolidou:

- avaliação integral A × B em validação e teste;
- métricas de presença por imagem e de localização por caixas;
- escolha justificada do Modelo A;
- publicação dos checkpoints A e B;
- download automático com validação de tamanho e SHA-256;
- seis painéis de acertos e erros do Modelo A;
- protocolo de validação com público-alvo;
- recuperação de logs e artefatos experimentais;
- manifesto determinístico das evidências;
- documentação explícita das evidências ainda ausentes.

---

## 4. Arquitetura da solução

O fluxo principal da aplicação é:

```text
Imagem JPG/PNG
      │
      ▼
Normalização RGB e correção EXIF
      │
      ▼
Letterbox para 640 px e tensor normalizado
      │
      ▼
YOLOv7 + Non-Maximum Suppression
      │
      ▼
Detecções: classe, confiança e coordenadas
      │
      ├──► Regra de alerta: normal / atenção / alto / elevado
      ├──► Imagem anotada
      ├──► Tabela de detecções
      ├──► CSV da análise
      └──► Latência e dispositivo
```

### 4.1 Camadas do sistema

| Camada | Responsabilidade | Implementação principal |
|---|---|---|
| Interface | upload, limiar, apresentação e downloads | `app.py` |
| Inferência | carga do YOLOv7, pré-processamento, NMS e coordenadas | `src/detector.py` |
| Domínio | tipos imutáveis de detecção e resultado | `src/domain.py` |
| Alertas | regras para fumaça, fogo, ambos ou nenhum | `src/alert_service.py` |
| Imagem e exportação | normalização, desenho, tabela e CSV | `src/image_processing.py` |
| Checkpoints | manifesto, download e validação SHA-256 | `src/weights.py` |
| Dados | auditoria, limpeza e amostragem estratificada | `src/prepare_dfire.py`, `src/clean_dfire.py`, `src/create_dfire_subset.py` |
| Experimentos | treino, avaliação e consolidação | `src/run_baseline.py`, `scripts/evaluate_e3.py` |
| Métricas por imagem | AP, precisão, recall, F1 e alertas negativos | `src/evaluate_image_level.py` |
| Evidência visual | painéis de TP, FP e FN | `scripts/generate_error_panels.py` |
| Reprodutibilidade | instalação fixada e auditoria de evidências | `scripts/setup_yolov7.py`, `scripts/audit_evidence.py` |

---

## 5. Componentes implementados

### 5.1 Interface web em Gradio

O arquivo `app.py` implementa uma aplicação local com:

- upload de imagem JPG ou PNG;
- conversão da entrada para uma imagem PIL em RGB;
- controle de limiar de confiança entre `0,10` e `0,90`, com valor inicial `0,25`;
- botão de análise;
- quatro imagens de exemplo com licença verificada;
- imagem anotada com caixas e rótulos;
- cartão de alerta contextual;
- tabela de detecções;
- tempo de inferência;
- dispositivo utilizado, CPU ou GPU;
- limiar efetivamente aplicado;
- quantidade de detecções;
- download da imagem anotada;
- download do CSV;
- botão para limpar os resultados.

A interface informa explicitamente que o sistema é um protótipo acadêmico. O detector é carregado uma única vez por processo com `lru_cache`, reduzindo o custo das análises posteriores.

Os arquivos gerados ficam em um diretório temporário de sessão, removido ao encerrar o processo. Não há banco de dados nem histórico persistente das imagens analisadas.

### 5.2 Tipos de domínio

`src/domain.py` define estruturas imutáveis com `dataclass`, `frozen=True` e `slots=True`:

- `Detection`: ID da classe, nome, confiança e coordenadas `x1`, `y1`, `x2`, `y2`;
- `PredictionResult`: tupla de detecções, latência, dispositivo e limiar.

Essa separação evita acoplamento direto da interface com os tensores internos do PyTorch.

### 5.3 Regras de alerta

`src/alert_service.py` classifica o resultado em quatro estados:

| Classes detectadas | Nível | Mensagem principal |
|---|---|---|
| nenhuma | normal | nenhum indício visual detectado |
| fumaça | atenção | possível fumaça |
| fogo | alto | possível foco de fogo |
| fumaça e fogo | elevado | possíveis sinais de fogo e fumaça |

As mensagens reforçam a necessidade de revisão humana. O HTML gerado usa escape dos textos e cores conhecidas para reduzir risco de injeção de conteúdo.

### 5.4 Processamento de imagem e CSV

`src/image_processing.py` implementa:

- correção da orientação EXIF;
- conversão de modos suportados para RGB;
- desenho de caixas com cores específicas por classe;
- rótulo com classe e confiança percentual;
- preservação do tamanho da imagem;
- transformação das detecções em linhas de tabela;
- exportação em CSV com codificação UTF-8 com BOM.

O CSV contém arquivo, indicador de detecção, classe, confiança, coordenadas, limiar, latência e dispositivo. Mesmo quando não há detecção, uma linha é gravada para registrar as condições da análise.

### 5.5 Adaptador YOLOv7

`src/detector.py` encapsula o YOLOv7 oficial e implementa:

- validação dos caminhos do checkpoint e do código YOLOv7;
- aliases de compatibilidade para APIs antigas do NumPy;
- seleção automática de GPU quando disponível e fallback para CPU;
- carga do checkpoint com `attempt_load`;
- validação de que o modelo possui duas classes;
- ajuste do tamanho de entrada ao stride da rede;
- inferência em meia precisão na GPU;
- aquecimento do modelo na GPU;
- normalização do tensor para `[0, 1]`;
- `letterbox` para a resolução de entrada;
- Non-Maximum Suppression com IoU `0,45`;
- reescala das caixas para a resolução original;
- medição sincronizada da latência;
- ordenação e conversão dos resultados para tipos de domínio.

As classes do projeto são:

```text
0 = fumaça
1 = fogo
```

### 5.6 Tratamento de erros

A interface trata separadamente:

- imagem ausente;
- limiar fora da faixa aceita;
- checkpoint ausente ou inválido;
- YOLOv7 não instalado;
- incompatibilidade do checkpoint;
- falta de memória de GPU;
- erros inesperados registrados no terminal.

As mensagens técnicas são convertidas em orientações compreensíveis para o usuário.

### 5.7 Gerenciamento de checkpoints

`src/weights.py`, `scripts/download_weights.py` e `weights/weights_manifest.json` implementam um fluxo seguro de distribuição dos modelos.

O manifesto registra, para cada modelo:

- descrição;
- ID e URL no Google Drive;
- destino local;
- tamanho exato;
- hash SHA-256 esperado.

O download é feito para um arquivo temporário. O destino definitivo só é substituído depois da validação de tamanho e hash. Um checkpoint íntegro já existente não é baixado novamente. Downloads interrompidos ou corrompidos não sobrescrevem o arquivo válido.

| Modelo | Configuração | Tamanho | SHA-256 |
|---|---|---:|---|
| A | 10 épocas, `freeze=50` | 74.786.433 bytes | `ed4120fa4e343fdb275ff5e5b9a737a62ebe2c01797f6ad2299b03907a083907` |
| B | 10 épocas, `freeze=0`, `seed=42` | 74.785.217 bytes | `c48d5a79221c37a597a577455dcdcc0da7597e1d5665e53727c049e394b05f5f` |

### 5.8 Preparação e auditoria do D-Fire

`src/prepare_dfire.py` audita o dataset e produz evidências sobre:

- decodificação e dimensões das imagens;
- classes presentes nas anotações;
- coordenadas YOLO normalizadas;
- caixas com área zero;
- caixas fora dos limites;
- rótulos ausentes;
- rótulos sem imagem correspondente;
- IDs inesperados;
- hashes SHA-256;
- duplicatas dentro e entre partições;
- comparação com listas oficiais de treino, validação e teste;
- exemplos anotados de fumaça, fogo, ambas as classes e negativos.

`src/clean_dfire.py` cria uma cópia derivada dos dados e registra as alterações em `cleaning.csv`, preservando os arquivos de origem.

`src/create_dfire_subset.py` cria um subconjunto estratificado por presença de classes, com semente controlada. As categorias são:

- sem ocorrência;
- somente fumaça;
- somente fogo;
- fumaça e fogo.

### 5.9 Treinamento e baseline

`src/run_baseline.py` automatiza:

- registro do commit do YOLOv7, ambiente, Python, plataforma, PyTorch e GPU;
- chamada do `train.py` oficial;
- preservação do log de treino;
- localização do `best.pt`;
- chamada do `test.py`;
- preservação do log de teste.

O script aceita caminhos, épocas, batch, resolução, workers, dispositivo, quantidade de camadas congeladas e nome da execução.

### 5.10 Avaliação por presença na imagem

`src/evaluate_image_level.py` separa a tarefa de detecção por caixas da pergunta operacional: “há fumaça ou fogo nesta imagem?”.

Para cada classe, a maior confiança entre as caixas é usada como escore da imagem. O módulo calcula:

- Average Precision por imagem;
- precisão;
- recall;
- F1;
- verdadeiros positivos;
- falsos positivos;
- falsos negativos;
- verdadeiros negativos;
- taxa de alerta em imagens negativas.

O limiar é escolhido na validação pela maximização do F1 e reutilizado sem alteração no teste.

### 5.11 Avaliação A × B reproduzível

`scripts/evaluate_e3.py` executa a avaliação completa dos dois modelos e:

- verifica as quantidades esperadas de imagens;
- calcula SHA-256 dos checkpoints;
- chama explicitamente `test.py --task val` e `test.py --task test`;
- salva caixas e confianças preditas;
- executa as métricas por imagem;
- transfere os limiares escolhidos na validação para o teste;
- preserva logs de cada etapa;
- gera `run_config.json`, `summary.csv` e `summary.json`.

Por padrão, o procedimento exige exatamente 3.099 imagens de validação e 4.306 de teste. Existe uma opção para permitir contagens diferentes somente em ensaios parciais, que não devem ser apresentados como avaliação final.

### 5.12 Painéis de acertos e erros

`scripts/generate_error_panels.py` classifica casos binários e gera seis painéis:

1. acertos de fumaça;
2. acertos de fogo;
3. falsos positivos de fumaça;
4. falsos positivos de fogo;
5. falsos negativos de fumaça;
6. falsos negativos de fogo.

Cada painel contém quatro imagens. Caixas verdes representam os rótulos de referência e caixas vermelhas representam predições da classe analisada que alcançaram o limiar escolhido na validação. O `panels_manifest.json` registra imagem, classe, caso, escore e limiar.

### 5.13 Auditoria de evidências

`scripts/audit_evidence.py` cria um manifesto determinístico com:

- caminho;
- tamanho;
- SHA-256;
- número de células de código de cada notebook;
- número de células executadas;
- número de células com saídas;
- indicação de evidência de execução completa.

Esse mecanismo permite distinguir uma receita reproduzível de uma evidência histórica de execução.

### 5.14 Preparação do YOLOv7

`scripts/setup_yolov7.py` clona e fixa o repositório oficial no commit:

```text
a207844b1ce82d204ab36d87d496728d3d2348e7
```

Isso reduz variação causada por mudanças posteriores no código externo.

---

## 6. Dados e preparação

### 6.1 Dataset

Foi utilizado o D-Fire, com anotações no formato YOLO para fumaça e fogo. O espelho Kaggle foi usado como alternativa de aquisição durante os experimentos.

### 6.2 Distribuição utilizada

| Partição | Imagens | Finalidade |
|---|---:|---|
| Treino | 14.122 | ajuste dos Modelos A e B |
| Validação | 3.099 | comparação e escolha dos limiares |
| Teste | 4.306 | avaliação final preservada |
| **Total** | **21.527** | — |

### 6.3 Problemas encontrados e limpeza

A auditoria inicial encontrou 397 caixas inválidas:

- 379 caixas ultrapassavam os limites normalizados da imagem;
- 18 caixas possuíam área zero.

As 379 caixas foram recortadas para o intervalo `[0, 1]`, preservando pelo menos 85,06% da área original. As 18 caixas sem área foram removidas. Após a limpeza, permaneceram:

- 11.854 caixas de fumaça;
- 14.685 caixas de fogo;
- 26.539 caixas válidas no total.

Imagens negativas foram mantidas com rótulos vazios, pois são importantes para medir falsos alertas.

### 6.4 Subconjunto da E2

O subconjunto inicial de 3.000 imagens de treino, selecionado com `seed=42`, foi distribuído em:

| Categoria | Imagens |
|---|---:|
| Sem ocorrência | 1.372 |
| Somente fumaça | 815 |
| Somente fogo | 163 |
| Fumaça e fogo | 650 |

### 6.5 Risco residual dos dados

A equivalência integral dos IDs do espelho Kaggle com as listas oficiais do D-Fire não foi encerrada. O código para comparação foi implementado, mas a disponibilidade e conferência completa das listas oficiais permanecem como pendência metodológica.

Também permanece o risco de imagens visualmente muito semelhantes ou quadros correlatos entre partições, apesar da auditoria por hashes detectar duplicatas exatas.

---

## 7. Configuração experimental

### 7.1 Ambiente e dependências

Os experimentos foram executados principalmente no Google Colab com GPU Tesla T4. O projeto separa dependências gerais, da aplicação e do Colab nos arquivos:

- `requirements.txt`;
- `requirements-app.txt`;
- `requirements-colab.txt`.

No Colab da E2 foram registrados Python 3.13 e PyTorch 2.14.1 com CUDA 13.0. O pin antigo `numpy<1.24` do YOLOv7 não compila nesse ambiente. Por isso, Torch, torchvision, NumPy e Protobuf foram mantidos sob responsabilidade do runtime, e as demais dependências foram instaladas pela lista versionada.

Uma camada de compatibilidade em `src/yolov7_compat/sitecustomize.py` mapeia `np.trapz` para `np.trapezoid` quando necessário.

Para a aplicação local, a versão recomendada é Python 3.12. O Python 3.14 foi evitado por incompatibilidade observada com a versão utilizada do Gradio.

### 7.2 Configurações principais

| Parâmetro | Modelo A | Modelo B |
|---|---|---|
| Arquitetura | YOLOv7 P5 | YOLOv7 P5 |
| Inicialização | `yolov7_training.pt` | `yolov7_training.pt` |
| Imagens de treino | 14.122 | 14.122 |
| Épocas | 10 | 10 |
| Resolução | 640 × 640 | 640 × 640 |
| Batch | 8 | 8 |
| Camadas congeladas | 50 | 0 |
| Semente | execução preservada | 42 |
| Uso final | aplicação Gradio | comparação |

O Modelo C de descongelamento gradual foi documentado, mas não executado no escopo final.

### 7.3 Protocolo de avaliação

O protocolo implementado foi:

1. treinar cada configuração nos mesmos dados;
2. avaliar os checkpoints na validação;
3. preservar predições com classe e confiança;
4. calcular os escores por imagem;
5. escolher um limiar por classe que maximize F1 na validação;
6. reutilizar os mesmos limiares no teste;
7. reportar separadamente métricas por imagem e por caixas;
8. comparar falsos alertas em imagens negativas;
9. analisar qualitativamente acertos e falhas.

Os limiares finais foram:

| Modelo | Fumaça | Fogo |
|---|---:|---:|
| A | 0,191284 | 0,267090 |
| B | 0,191772 | 0,295654 |

---

## 8. Resultados

### 8.1 E2 — baseline e fine-tuning curto

As execuções da E2 usaram 3.000 imagens de treino e 3 épocas.

| Configuração | Precisão | Recall | mAP@0.5 | mAP@0.5:0.95 | Tempo de treino |
|---|---:|---:|---:|---:|---:|
| Baseline `freeze=50` | 0,399 | 0,378 | 0,322 | 0,128 | 620,4 s |
| Fine-tuning `freeze=0` | 0,317 | 0,284 | 0,204 | 0,0694 | 771,5 s |

O ajuste de todas as camadas foi aproximadamente 24% mais lento e apresentou desempenho inferior. A interpretação registrada é que três épocas foram insuficientes para estabilizar todas as camadas com os hiperparâmetros utilizados.

Resultados por classe do baseline da E2:

| Classe | Precisão | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Fumaça | 0,455 | 0,439 | 0,371 | 0,162 |
| Fogo | 0,344 | 0,318 | 0,273 | 0,0946 |

Esses números pertencem às execuções curtas da E2 e não devem ser confundidos com os modelos finais de 10 épocas.

### 8.2 Presença por imagem — validação

| Modelo | Classe | AP | Precisão | Recall | F1 | Alerta em negativas |
|---|---|---:|---:|---:|---:|---:|
| A | Fumaça | 0,9500 | 0,8729 | 0,9213 | 0,8964 | 13,43% |
| A | Fogo | 0,9793 | 0,9256 | 0,9488 | 0,9371 | 3,02% |
| B | Fumaça | 0,8965 | 0,7846 | 0,8787 | 0,8290 | 24,14% |
| B | Fogo | 0,9597 | 0,8890 | 0,9204 | 0,9044 | 4,55% |

O Modelo A venceu nas duas classes antes da avaliação final no teste.

### 8.3 Presença por imagem — teste

| Modelo | Classe | AP | Precisão | Recall | F1 | Alerta em negativas |
|---|---|---:|---:|---:|---:|---:|
| A | Fumaça | 0,9471 | 0,8772 | 0,9029 | 0,8899 | 11,82% |
| A | Fogo | 0,9748 | 0,9124 | 0,9336 | 0,9229 | 3,13% |
| B | Fumaça | 0,8835 | 0,7714 | 0,8645 | 0,8153 | 23,96% |
| B | Fogo | 0,9535 | 0,8762 | 0,9076 | 0,8916 | 4,48% |

Matrizes binárias do Modelo A no teste:

| Classe | VP | FP | FN | VN | Positivas | Negativas |
|---|---:|---:|---:|---:|---:|---:|
| Fumaça | 1.879 | 263 | 202 | 1.962 | 2.081 | 2.225 |
| Fogo | 1.041 | 100 | 74 | 3.091 | 1.115 | 3.191 |

Matrizes binárias do Modelo B no teste:

| Classe | VP | FP | FN | VN | Positivas | Negativas |
|---|---:|---:|---:|---:|---:|---:|
| Fumaça | 1.799 | 533 | 282 | 1.692 | 2.081 | 2.225 |
| Fogo | 1.012 | 143 | 103 | 3.048 | 1.115 | 3.191 |

O maior ganho prático do Modelo A aparece na redução de falsos alertas de fumaça: 11,82% das imagens negativas, contra 23,96% no Modelo B.

### 8.4 Localização por caixas — teste

| Modelo | Classe | Precisão | Recall | AP@0.50 | AP@0.50:0.95 |
|---|---|---:|---:|---:|---:|
| A | Geral | 0,669 | 0,667 | 0,699 | 0,355 |
| A | Fumaça | 0,717 | 0,711 | 0,742 | 0,401 |
| A | Fogo | 0,621 | 0,624 | 0,655 | 0,309 |
| B | Geral | 0,645 | 0,604 | 0,645 | 0,327 |
| B | Fumaça | 0,683 | 0,621 | 0,667 | 0,354 |
| B | Fogo | 0,606 | 0,588 | 0,622 | 0,299 |

### 8.5 Decisão final do modelo

O Modelo A foi mantido na aplicação porque:

- apresentou maior AP, precisão, recall e F1 por imagem nas duas classes;
- apresentou menor taxa de alerta em imagens negativas;
- apresentou maior AP de localização geral e por classe;
- já estava integrado e operacional na aplicação;
- possui checkpoint publicado e validado.

Essa decisão é sustentada pela avaliação integral de 3.099 imagens de validação e 4.306 imagens de teste para os dois modelos.

---

## 9. Análise qualitativa de falhas

Os painéis finais foram gerados sobre o teste do D-Fire usando o Modelo A e os limiares escolhidos exclusivamente na validação.

### 9.1 Acertos observados

- fumaça extensa e visualmente definida;
- fogo visível em diferentes cenários;
- cenas noturnas com sinais claros;
- detecções de ambas as classes em condições favoráveis.

### 9.2 Falsos positivos observados

- nuvens com textura semelhante a fumaça;
- brilho solar e regiões superexpostas;
- iluminação noturna semelhante a chama;
- regiões ambíguas ou plausíveis sem rótulo correspondente no dataset.

Alguns falsos positivos são falsos em relação à anotação de referência, embora a cena contenha indícios visualmente plausíveis. Isso mostra que parte da análise de erro também depende da qualidade e completude dos rótulos.

### 9.3 Falsos negativos observados

- fumaça fina;
- fumaça distante;
- focos pequenos de fogo;
- fogo distante;
- iluminação difícil;
- escores abaixo do limiar operacional.

### 9.4 Consequência para o uso

O ajuste do limiar produz uma troca entre sensibilidade e falsos alertas. A interface permite alterar esse valor para investigação, mas o usuário deve interpretar a mudança com cautela. Uma ausência de detecção não prova ausência de risco.

---

## 10. Aplicação e experiência de uso

### 10.1 Fluxo do usuário

1. iniciar a aplicação;
2. enviar uma imagem ou selecionar um exemplo;
3. ajustar o limiar, se necessário;
4. clicar em **Analisar imagem**;
5. observar caixas, classes, confiança e alerta;
6. consultar latência e dispositivo;
7. baixar a imagem anotada ou o CSV;
8. revisar o resultado antes de qualquer encaminhamento.

### 10.2 Exemplos fornecidos

O repositório inclui quatro exemplos com licença verificada:

- fogo e fumaça;
- incêndio florestal;
- fumaça distante;
- floresta com neblina.

Eles apoiam a demonstração de acertos, casos difíceis e efeito do limiar.

### 10.3 Validação com público-alvo

Foi preparado um protocolo para uma a três pessoas, como brigadistas, técnicos de segurança, guardas-parque ou operadores de monitoramento. O protocolo contém tarefas cronometradas, escala de concordância e perguntas abertas.

Essa validação **não foi executada**. Não há resultados simulados. Portanto, não existem evidências reais sobre tempo de tarefa, compreensão dos alertas ou percepção de utilidade pelo público-alvo.

---

## 11. Testes automatizados

O repositório contém **26 casos de teste** distribuídos em sete arquivos. Eles cobrem:

| Área | Cobertura |
|---|---|
| Alertas | nenhum indício, fumaça, fogo e ambas as classes |
| Imagens | conversão RGBA→RGB, preservação de tamanho e CSV sem detecção |
| Dados | dataset válido, classe inválida, caixa sem área, caixa fora da imagem, duplicatas, listas oficiais e seleção reproduzível |
| Métricas | AP, falsos alertas, escolha de limiar e separação das classes |
| Checkpoints | download válido, cache íntegro, corrupção e interrupção |
| Painéis | classificação TP/FP/FN/TN e validade dos exemplos |
| Evidências | detecção de notebook sem saídas e geração do manifesto |

Comando previsto:

```powershell
python -m unittest discover -s tests -v
```

### 11.1 Verificação nesta consolidação

A execução dos testes foi tentada em 7 de dezembro de 2026, mas o ambiente local analisado não possuía um interpretador Python acessível: o alias `python.exe` não pôde ser iniciado e o launcher `py` informou que não havia versões instaladas. Portanto, esta consolidação confirma a existência e o escopo dos 26 testes por inspeção do repositório, mas **não registra uma nova execução bem-sucedida da suíte**.

O README informa 18 testes, número que está desatualizado em relação aos 26 métodos atualmente presentes.

---

## 12. Reprodutibilidade e evidências

### 12.1 Artefatos preservados

Foram versionados:

- configuração da avaliação;
- hashes dos Modelos A e B;
- oito logs completos da avaliação A × B;
- quatro CSVs por imagem;
- quatro relatórios JSON por imagem;
- resumos consolidados em CSV e JSON;
- `results.txt`, `opt.yaml`, `hyp.yaml` e configuração do treinamento B;
- seis painéis visuais e seu manifesto;
- manifesto SHA-256 das evidências;
- notebooks-fonte reproduzíveis;
- scripts de preparação, treinamento, avaliação e auditoria.

O ZIP completo da avaliação, com milhares de predições YOLO, permanece fora do Git. Seu SHA-256 registrado é:

```text
a7a39d651d485fc22c46315067afb7561b8ba5109cebe92cb5bb36a58391a268
```

### 12.2 Evidências ausentes

Os quatro notebooks versionados não preservam `execution_count` nem saídas. Eles são receitas reproduzíveis, mas não comprovam por si mesmos a execução histórica.

Também não foram localizados:

- versão executada ou HTML dos notebooks experimentais;
- `train.log` separado do Modelo B;
- pasta original e artefatos de treinamento do Modelo A além do checkpoint;
- histórico interno de treino do checkpoint A, removido pelo `strip_optimizer`.

O notebook `Untitled4.ipynb` foi excluído das evidências porque usava somente três imagens, predições simuladas e células auxiliares de edição. Ele não comprova os experimentos reais.

### 12.3 Controle de versão

O histórico analisado mostra branches específicas por entrega e commits incrementais para aplicação, avaliação, publicação de checkpoints, painéis e evidências. A tag local `e3` aponta para o commit `1be20ac`.

Pendência: publicar a tag no remoto com `git push origin e3`.

---

## 13. Segurança, privacidade e uso responsável

### 13.1 Medidas implementadas

- arquivos temporários são removidos ao encerrar a aplicação;
- não há histórico automático nem banco de dados;
- o HTML de alerta escapa textos;
- checkpoints são verificados por tamanho e SHA-256;
- downloads incompletos não substituem arquivos íntegros;
- credenciais, chaves, datasets e pesos pesados são excluídos pelo `.gitignore`;
- mensagens da interface reforçam a revisão humana;
- não foram fabricados resultados para preencher lacunas experimentais.

### 13.2 Limites de segurança operacional

O sistema não deve:

- acionar emergências automaticamente;
- substituir sensores de fumaça ou calor certificados;
- ser tratado como garantia de ausência de incêndio;
- ser usado sem avaliação do ambiente e dos custos de falsos positivos e falsos negativos;
- ser implantado em produção apenas com os resultados acadêmicos atuais.

---

## 14. Limitações atuais

1. **Generalização:** o desempenho foi medido no D-Fire; outros ambientes, câmeras, climas e condições de iluminação podem produzir resultados diferentes.
2. **Uma execução principal por configuração:** A e B não foram repetidos com múltiplas sementes, portanto não há média e desvio-padrão.
3. **Dataset:** a equivalência completa do espelho Kaggle com as listas oficiais ainda não foi encerrada.
4. **Rótulos:** casos visualmente plausíveis podem estar ausentes nas anotações de referência.
5. **Objetos pequenos e distantes:** permanecem uma fonte importante de falsos negativos.
6. **Elementos semelhantes:** nuvens, neblina, reflexos e luzes podem causar falsos positivos.
7. **Validação de uso:** o protocolo existe, mas não foi aplicado a representantes do público-alvo.
8. **Evidência histórica:** notebooks executados e artefatos completos do Modelo A não foram recuperados.
9. **Latência consolidada:** a aplicação mede latência por inferência, mas não há estudo agregado de desempenho em CPU e GPU no relatório experimental.
10. **Entrada:** a interface atual analisa imagens individuais, não vídeo ou fluxo contínuo.
11. **Persistência:** não existe dashboard, histórico, autenticação, API ou integração com sistemas de monitoramento.
12. **Modelo gradual e arquiteturas alternativas:** o Modelo C, FireNet, SmokeNet RGB e U-Net não foram concluídos.

---

## 15. Estrutura do repositório

```text
smoak-detector-ia/
├── app.py                         # aplicação Gradio
├── RELATORIO_COMPLETO_PROJETO.md # este relatório consolidado
├── README.md                      # instruções e estado da E4
├── CONTRIBUTING.md                # fluxo de contribuição
├── requirements*.txt              # dependências por ambiente
├── data/
│   └── README.md                  # orientação sobre os dados
├── docs/                          # protocolos e documentação por etapa
├── examples/                      # imagens licenciadas de demonstração
├── notebooks/                     # receitas E2 e E3 para Colab
├── output/pdf/                    # relatório PDF histórico da E2
├── results/
│   ├── e3_item_1_1/               # métricas, logs e resumos A × B
│   ├── e4_item_1_3/               # painéis de acertos e erros
│   └── e4_item_2_1/               # evidências e manifesto
├── scripts/
│   ├── audit_evidence.py
│   ├── download_weights.py
│   ├── evaluate_e3.py
│   ├── generate_error_panels.py
│   └── setup_yolov7.py
├── src/
│   ├── alert_service.py
│   ├── clean_dfire.py
│   ├── create_dfire_subset.py
│   ├── detector.py
│   ├── domain.py
│   ├── evaluate_image_level.py
│   ├── image_processing.py
│   ├── prepare_dfire.py
│   ├── run_baseline.py
│   ├── weights.py
│   └── yolov7_compat/
├── tests/                         # 26 testes automatizados
└── weights/
    └── weights_manifest.json      # metadados dos checkpoints
```

Dados, checkpoints, código de terceiros e artefatos pesados não são versionados diretamente.

---

## 16. Instalação e execução

### 16.1 Pré-requisitos

- Python 3.12;
- Git;
- acesso à internet no primeiro uso ou checkpoint já disponível;
- GPU NVIDIA opcional.

### 16.2 Ambiente virtual no Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Instale Torch e torchvision conforme CPU ou CUDA pelo seletor oficial do PyTorch. Em seguida:

```powershell
python -m pip install -r requirements-app.txt
python scripts/setup_yolov7.py
```

### 16.3 Checkpoints

Somente o modelo da aplicação:

```powershell
python scripts/download_weights.py
```

Modelos A e B:

```powershell
python scripts/download_weights.py --all
```

### 16.4 Aplicação

```powershell
python app.py
```

Na inicialização, o Modelo A é baixado e validado automaticamente caso esteja ausente ou corrompido.

### 16.5 Testes

```powershell
python -m unittest discover -s tests -v
```

### 16.6 Auditoria das evidências

```powershell
python scripts/audit_evidence.py
```

### 16.7 Avaliação completa

O procedimento reproduzível está em `scripts/evaluate_e3.py` e requer o D-Fire preparado, os dois checkpoints e o YOLOv7 configurado. Os caminhos e opções para CPU local ou GPU são detalhados em `docs/e3_etapa_1_1.md`.

---

## 17. Próximos passos recomendados

### Prioridade alta

1. instalar/configurar Python 3.12 no ambiente local e executar novamente os 26 testes;
2. atualizar o README de 18 para 26 testes;
3. executar a validação de uso com participantes reais;
4. recuperar notebooks executados ou exportações HTML, se ainda existirem;
5. repetir A e B com sementes 42, 43 e 44 e reportar média e desvio-padrão;
6. concluir a conferência das partições com as listas oficiais do D-Fire.

### Prioridade técnica

7. medir latência, memória e throughput em CPU e GPU;
8. calibrar limiares para diferentes custos operacionais;
9. ampliar e revisar exemplos difíceis e rótulos ambíguos;
10. testar aumento de dados voltado a fumaça fina, objetos pequenos e condições noturnas;
11. avaliar o treinamento gradual planejado;
12. comparar com FireNet para presença de fogo e uma variante RGB de SmokeNet;
13. considerar segmentação somente após produzir máscaras revisadas manualmente;
14. avaliar vídeo, rastreamento temporal e persistência de alertas para reduzir ruído quadro a quadro.

### Prioridade de produto

15. criar uma API separada da interface;
16. adicionar autenticação e política de retenção antes de armazenar imagens;
17. implementar histórico auditável apenas com consentimento e requisitos claros;
18. integrar revisão humana e confirmação do alerta;
19. estabelecer monitoramento de drift e reavaliação periódica antes de qualquer uso real.

---

## 18. Conclusão

O Smoak Detector AI alcançou o objetivo acadêmico de construir um pipeline funcional e auditável para detecção de fumaça e fogo. O projeto inclui preparação de dados, treinamento, avaliação, aplicação, distribuição segura dos modelos, análise visual de falhas e testes automatizados.

O resultado experimental mais importante é a superioridade consistente do Modelo A sobre o Modelo B nas condições avaliadas. No teste por imagem, o Modelo A alcançou F1 de **0,8899 para fumaça** e **0,9229 para fogo**, além de reduzir substancialmente os alertas de fumaça em imagens negativas. Na localização por caixas, alcançou AP@0.50 geral de **0,699**.

Ao mesmo tempo, o projeto registra de forma transparente suas limitações: ausência de repetições com múltiplas sementes, validação de uso ainda não realizada, lacunas nas evidências históricas e riscos de generalização. Essa separação entre resultados medidos, receitas reproduzíveis e evidências ausentes é um ponto central da qualidade metodológica da entrega.

O protótipo está adequado para demonstração, estudo e continuação experimental. Para uso operacional, ainda são necessárias validação externa, avaliação do público-alvo, testes em novos domínios, monitoramento contínuo e integração com processos formais de segurança.

---

## 19. Referências e documentos internos

- WANG, Chien-Yao; BOCHKOVSKIY, Alexey; LIAO, Hong-Yuan Mark. *YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023, p. 7464–7475. DOI: [10.1109/CVPR52729.2023.00721](https://doi.org/10.1109/CVPR52729.2023.00721).

- `README.md` — estado e instruções da entrega E4;
- `docs/e2_dados_baseline.md` — protocolo e resultados da E2;
- `docs/e3_experimentos.md` — protocolo experimental da E3;
- `docs/e3_etapa_1_1.md` — reprodução da avaliação A × B;
- `docs/e4_item_1_2.md` — publicação e integridade dos checkpoints;
- `docs/e4_item_1_3.md` — painéis e análise de falhas;
- `docs/e4_validacao_uso.md` — protocolo de validação com participantes;
- `docs/e4_item_2_1.md` — evidências e limitações documentais;
- `docs/experimentos.md` — registro cronológico dos experimentos;
- `results/e3_item_1_1/README.md` — métricas finais consolidadas;
- `results/e4_item_1_3/README.md` — evidências visuais;
- `results/e4_item_2_1/README.md` — evidências recuperadas;
- repositório oficial do YOLOv7, fixado no commit `a207844b1ce82d204ab36d87d496728d3d2348e7`;
- D-Fire Dataset, utilizado como fonte das imagens e anotações.
