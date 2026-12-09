# Smoak Detector AI — Delivery E4

Protótipo acadêmico para detecção visual de indícios de **fumaça** e **fogo** em
imagens. O projeto usa YOLOv7 para localização por caixas e oferece uma
aplicação web local em Gradio para demonstração.

## Estado atual

A E4 parte da aplicação e dos modelos produzidos na E3 para corrigir as
pendências apontadas na revisão técnica. A primeira correção concluída foi a
avaliação integral e reproduzível dos modelos A e B nas partições de validação
e teste do D-Fire.

- **Modelo A:** YOLOv7, 10 épocas e `freeze=50`. É o modelo atualmente usado
  pela aplicação Gradio.
- **Modelo B:** YOLOv7, 10 épocas, `freeze=0` e `seed=42`. O treinamento foi
  concluído e o checkpoint está preservado no Google Drive.
- **Modelo C gradual:** retirado do escopo desta entrega.

A avaliação completa A × B foi executada em 3.099 imagens de validação e 4.306
imagens de teste. O Modelo A venceu nas métricas de presença por imagem e de
localização por caixas; por isso, permanece como o modelo da aplicação.

## Correções da E4

- [x] **1.1 — Recuperação e geração de métricas:** avaliação A × B concluída
  em validação e teste, com predições, configuração, hashes e relatórios
  preservados em [`results/e3_item_1_1/`](results/e3_item_1_1/README.md).
- [x] **1.2 — Disponibilização dos checkpoints:** A e B publicados no Google
  Drive como leitura pública por link; download automático e integridade por
  SHA-256 validados em [`docs/e4_item_1_2.md`](docs/e4_item_1_2.md).
- [x] **1.3 — Encerrado no escopo atual:** os seis painéis do teste, os
  exemplos licenciados e o protocolo de avaliação estão concluídos. A
  validação com representantes do público-alvo não foi realizada e permanece
  registrada como limitação, sem dados simulados. O acompanhamento está em
  [`docs/e4_item_1_3.md`](docs/e4_item_1_3.md). A tag local `e3` aponta para o
  commit final da entrega anterior (`1be20ac`).
- [ ] **2.1 — Evidências e controle de versão:** preservar notebooks
  executados e logs finais e concluir o versionamento dos artefatos exigidos.
  Logs completos da avaliação, CSVs por imagem e artefatos reais do treinamento
  B foram recuperados; a ausência das versões executadas dos notebooks e dos
  arquivos originais de treinamento A está documentada em
  [`docs/e4_item_2_1.md`](docs/e4_item_2_1.md).

Esta seção será atualizada a cada correção concluída na branch `delivery-e4`.

## Evidências visuais do Modelo A

Os painéis foram produzidos sobre a partição de teste do D-Fire, usando os
limiares escolhidos exclusivamente na validação: `0,191284` para fumaça e
`0,267090` para fogo. Caixas verdes são rótulos de referência; caixas
vermelhas são predições que efetivamente alcançaram o limiar. O manifesto e a
proveniência estão em
[`results/e4_item_1_3/`](results/e4_item_1_3/README.md).

### Acertos

<p>
  <img src="results/e4_item_1_3/panels/01_acerto_fumaca.png" width="49%" alt="Acertos de detecção de fumaça">
  <img src="results/e4_item_1_3/panels/02_acerto_fogo.png" width="49%" alt="Acertos de detecção de fogo">
</p>

### Falsos positivos

Os exemplos mostram confusão com nuvens, brilho solar, iluminação noturna e
regiões visualmente ambíguas. Alguns casos contêm sinais visuais plausíveis,
mas não possuem o rótulo da classe avaliada; por isso são falsos positivos em
relação à referência do conjunto.

<p>
  <img src="results/e4_item_1_3/panels/03_falso_positivo_fumaca.png" width="49%" alt="Falsos positivos de fumaça">
  <img src="results/e4_item_1_3/panels/04_falso_positivo_fogo.png" width="49%" alt="Falsos positivos de fogo">
</p>

### Falsos negativos

Os erros se concentram em fumaça fina ou distante e em focos de fogo muito
pequenos, distantes ou observados sob iluminação difícil.

<p>
  <img src="results/e4_item_1_3/panels/05_falso_negativo_fumaca.png" width="49%" alt="Falsos negativos de fumaça">
  <img src="results/e4_item_1_3/panels/06_falso_negativo_fogo.png" width="49%" alt="Falsos negativos de fogo">
</p>

## Aplicação entregue

A interface recebe uma imagem JPG ou PNG e apresenta:

- limiar de confiança ajustável entre `0,10` e `0,90`;
- caixas, classes e confiança das detecções;
- alertas para fumaça, fogo, ambos ou nenhuma indicação;
- tempo de inferência e dispositivo utilizado;
- download da imagem anotada e do CSV da análise;
- execução em GPU quando disponível e fallback para CPU;
- ausência de histórico automático ou banco de dados.

O sistema é um apoio experimental à triagem visual. Ele não substitui sensores
certificados, equipes de emergência ou protocolos de segurança.

## Executar a aplicação local

### Pré-requisitos

- Python 3.12;
- Git;
- acesso à internet no primeiro uso ou checkpoint A já disponível em
  `weights/smoak_detector_best.pt`;
- GPU NVIDIA opcional.

O Python 3.14 deve ser evitado neste projeto porque apresentou
incompatibilidade com a versão utilizada do Gradio.

### Instalação no Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Instale `torch` e `torchvision` conforme a opção CPU ou CUDA indicada pelo
[seletor oficial do PyTorch](https://pytorch.org/get-started/locally/). Depois:

```powershell
python -m pip install -r requirements-app.txt
python scripts/setup_yolov7.py
```

O script prepara o YOLOv7 no commit usado nos experimentos:

```text
a207844b1ce82d204ab36d87d496728d3d2348e7
```

### Iniciar

```powershell
python app.py
```

Antes de abrir o navegador, a aplicação baixa automaticamente o checkpoint A
quando ele estiver ausente ou inválido. O SHA-256 é verificado antes do
carregamento pelo YOLOv7.

## Checkpoints e download verificado

Os metadados versionados estão em
[`weights/weights_manifest.json`](weights/weights_manifest.json). O arquivo
existente só é substituído depois que tamanho e SHA-256 do download são
confirmados. Os dois arquivos estão compartilhados como **Qualquer pessoa com
o link — Leitor**, sem aparecer em pesquisas públicas do Drive.

| Modelo | Arquivo no Drive | SHA-256 |
|---|---|---|
| A — `freeze=50` | [smoak_detector_best.pt](https://drive.google.com/file/d/1bJBsSty3b996WmItd14JcutY8PolLFgr/view) | `ed4120fa4e343fdb275ff5e5b9a737a62ebe2c01797f6ad2299b03907a083907` |
| B — `freeze=0` | [modelo B — best.pt](https://drive.google.com/file/d/1gTHBbvvP1nuyPp6kghXbStnwFR4s8ZS_/view) | `c48d5a79221c37a597a577455dcdcc0da7597e1d5665e53727c049e394b05f5f` |

Para preparar somente o modelo usado pela aplicação:

```powershell
python scripts/download_weights.py
```

Para obter A e B:

```powershell
python scripts/download_weights.py --all
```

## Dados

Foi utilizado o D-Fire com duas classes:

```text
0 = fumaça
1 = fogo
```

Distribuição usada na E3:

| Partição | Imagens | Uso |
|---|---:|---|
| Treino | 14.122 | ajuste dos modelos A e B |
| Validação | 3.099 | escolha de configuração e limiar |
| Teste | 4.306 | avaliação final preservada |
| **Total** | **21.527** | — |

A preparação identificou 397 caixas inválidas: 379 ultrapassavam os limites da
imagem e 18 possuíam área zero. Após a limpeza, permaneceram 26.539 caixas
válidas: 11.854 de fumaça e 14.685 de fogo.

A auditoria da E3 também verifica:

- classes e coordenadas YOLO;
- rótulos ausentes ou sem imagem;
- IDs repetidos;
- hashes SHA-256 e duplicatas entre partições;
- seleção reproduzível por semente;
- exemplos anotados de fumaça, fogo, ambos e negativos.

A equivalência completa dos IDs do espelho Kaggle com as listas oficiais do
D-Fire continua registrada como pendência.

## Experimentos da E3

| Configuração | Modelo A | Modelo B |
|---|---|---|
| Arquitetura | YOLOv7 P5 | YOLOv7 P5 |
| Pesos iniciais | `yolov7_training.pt` | `yolov7_training.pt` |
| Imagens de treino | 14.122 | 14.122 |
| Épocas | 10 | 10 |
| Resolução | 640 × 640 | 640 × 640 |
| Batch | 8 | 8 |
| Camadas congeladas | 50 | 0 |
| Semente controlada | execução preservada | 42 |
| Situação | usado no Gradio | treinamento concluído |

Na validação por presença na imagem, o Modelo A superou o Modelo B nas duas
classes. No teste, o F1 do A foi 0,8899 para fumaça e 0,9229 para fogo, contra
0,8153 e 0,8916 no B. A taxa de alerta em imagens negativas também foi menor
no A: 11,82% contra 23,96% para fumaça e 3,13% contra 4,48% para fogo.

Os resultados completos e a configuração estão em
[`results/e3_item_1_1/`](results/e3_item_1_1/README.md).

O item 1.1 pode ser reproduzido fora do Colab com
[`scripts/evaluate_e3.py`](scripts/evaluate_e3.py). O script executa validação
e teste dos dois modelos a 640 px, exige as contagens completas, salva as
predições e consolida as métricas. Veja o
[passo a passo para CPU ou Kaggle](docs/e3_etapa_1_1.md).

Os resultados da E2 (`mAP@0.5` de 0,322 para `freeze=50` e 0,204 para
`freeze=0`) pertencem a execuções curtas de três épocas com somente 3.000
imagens de treino. Eles motivaram a E3, mas não são apresentados como métricas
dos modelos atuais de dez épocas.

## Google Colab

O notebook principal da entrega é:

[`notebooks/e3_experimentos_controlados.ipynb`](notebooks/e3_experimentos_controlados.ipynb)

Para executar apenas a correção do item 1.1 no Colab, sem repetir os
treinamentos, use:

[`notebooks/e3_revisao_item_1_1_colab.ipynb`](notebooks/e3_revisao_item_1_1_colab.ipynb)

Ele contém células alternativas para iniciar ou retomar treinamentos. Portanto,
não use **Executar tudo**. Os checkpoints e resultados são gravados diretamente
em `MyDrive/smoak-detector-ia` para sobreviver ao encerramento da sessão.

O notebook anterior,
[`notebooks/e3_treinamento_completo.ipynb`](notebooks/e3_treinamento_completo.ipynb),
é mantido como registro da geração do Modelo A.

## Testes

```powershell
python -m unittest discover -s tests -v
```

O projeto possui **18 testes automatizados** cobrindo:

- estados de alerta;
- normalização, anotação e CSV;
- classes e caixas inválidas;
- duplicatas entre partições;
- comparação de listas de IDs;
- seleção estratificada reproduzível;
- métricas de presença por imagem.

## Estrutura principal

```text
smoak-detector-ia/
├── app.py
├── weights/
│   └── smoak_detector_best.pt       # Modelo A, fora do Git
├── notebooks/
│   ├── e3_experimentos_controlados.ipynb
│   └── e3_treinamento_completo.ipynb
├── src/
│   ├── alert_service.py
│   ├── detector.py
│   ├── image_processing.py
│   ├── prepare_dfire.py
│   └── evaluate_image_level.py
├── tests/
├── docs/
├── requirements-app.txt
└── requirements-colab.txt
```

Imagens do dataset, pesos e checkpoints não são versionados por causa do
tamanho. O código, as configurações e os caminhos necessários para reproduzir
as execuções permanecem no repositório.

## Documentação

- [Protocolo e situação dos experimentos da E3](docs/e3_experimentos.md)
- [Registro cronológico dos experimentos](docs/experimentos.md)
- [Roteiro para apresentação da E3](docs/apresentacao_e3.md)
- [Decisões técnicas](docs/decisoes.md)
- [Documentação histórica da E2](docs/e2_dados_baseline.md)
- [Relatório PDF da E2](output/pdf/relatorio_e2_smoak_detector.pdf)

## Próximos passos

1. publicar os checkpoints e seus hashes conforme o item 1.2;
2. gerar os painéis de erros e realizar a validação de uso do item 1.3;
3. preservar os notebooks executados e logs finais no item 2.1;
4. repetir A e B com três sementes e reportar média e desvio-padrão;
5. analisar falsos positivos e falsos negativos;
6. testar FireNet para presença de fogo e uma variante RGB de SmokeNet;
7. considerar U-Net somente com máscaras revisadas manualmente.
