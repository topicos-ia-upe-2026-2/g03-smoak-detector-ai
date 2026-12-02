# Smoak Detector AI — Delivery E3

Protótipo acadêmico para detecção visual de indícios de **fumaça** e **fogo** em
imagens. O projeto usa YOLOv7 para localização por caixas e oferece uma
aplicação web local em Gradio para demonstração.

## Estado atual

A E3 transformou o pipeline experimental da entrega anterior em uma aplicação
local utilizável e ampliou o treinamento para toda a partição de treino do
D-Fire.

- **Modelo A:** YOLOv7, 10 épocas e `freeze=50`. É o modelo atualmente usado
  pela aplicação Gradio.
- **Modelo B:** YOLOv7, 10 épocas, `freeze=0` e `seed=42`. O treinamento foi
  concluído e o checkpoint está preservado no Google Drive.
- **Modelo C gradual:** retirado do escopo desta entrega.

A comparação final A × B não foi concluída porque o Colab bloqueou novas
sessões de GPU após o treinamento do B. Por isso, o projeto não declara um
vencedor nem apresenta métricas que não tenham sido medidas. A aplicação
permanece no Modelo A por continuidade da demonstração, não por comprovação de
superioridade sobre o B.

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
- checkpoint A em `weights/smoak_detector_best.pt`;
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

O navegador abrirá a aplicação local. Na primeira análise, o carregamento do
checkpoint pode levar alguns segundos.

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

O notebook está preparado para validar A e B, escolher limiares por F1 na
validação e executar o teste apenas no modelo selecionado. Essa etapa não foi
concluída nesta entrega por indisponibilidade de GPU.

Os resultados da E2 (`mAP@0.5` de 0,322 para `freeze=50` e 0,204 para
`freeze=0`) pertencem a execuções curtas de três épocas com somente 3.000
imagens de treino. Eles motivaram a E3, mas não são apresentados como métricas
dos modelos atuais de dez épocas.

## Google Colab

O notebook principal da entrega é:

[`notebooks/e3_experimentos_controlados.ipynb`](notebooks/e3_experimentos_controlados.ipynb)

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

1. concluir a validação completa A × B;
2. escolher o limiar na validação;
3. executar o teste uma única vez no modelo vencedor;
4. repetir A e B com três sementes e reportar média e desvio-padrão;
5. analisar falsos positivos e falsos negativos;
6. testar FireNet para presença de fogo e uma variante RGB de SmokeNet;
7. considerar U-Net somente com máscaras revisadas manualmente.
