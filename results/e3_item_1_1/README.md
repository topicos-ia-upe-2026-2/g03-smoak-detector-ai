# Evidências do item 1.1

Avaliação executada no Google Colab com GPU, resolução 640, batch 8 e o
`test.py` do YOLOv7. Foram processadas 3.099 imagens de validação e 4.306 de
teste para cada um dos modelos A e B. Os limiares foram escolhidos por F1 na
validação e reutilizados sem alteração no teste.

## Resultado por imagem no teste

| Modelo | Classe | AP | Precisão | Recall | F1 | Alerta em negativas |
|---|---|---:|---:|---:|---:|---:|
| A | fumaça | 0,9471 | 0,8772 | 0,9029 | 0,8899 | 11,82% |
| A | fogo | 0,9748 | 0,9124 | 0,9336 | 0,9229 | 3,13% |
| B | fumaça | 0,8835 | 0,7714 | 0,8645 | 0,8153 | 23,96% |
| B | fogo | 0,9535 | 0,8762 | 0,9076 | 0,8916 | 4,48% |

O Modelo A obteve maior AP, precisão, recall e F1 nas duas classes, além de
menor taxa de alerta em imagens negativas. Portanto, a permanência do Modelo A
na aplicação passa a ser sustentada pelos resultados de validação e teste.

## Localização por caixas no teste

| Modelo | Classe | Precisão | Recall | AP@0.50 | AP@0.50:0.95 |
|---|---|---:|---:|---:|---:|
| A | geral | 0,669 | 0,667 | 0,699 | 0,355 |
| A | fumaça | 0,717 | 0,711 | 0,742 | 0,401 |
| A | fogo | 0,621 | 0,624 | 0,655 | 0,309 |
| B | geral | 0,645 | 0,604 | 0,645 | 0,327 |
| B | fumaça | 0,683 | 0,621 | 0,667 | 0,354 |
| B | fogo | 0,606 | 0,588 | 0,622 | 0,299 |

Os arquivos `summary.csv`, `summary.json`, `run_config.json`, os oito arquivos
em `logs/`, os quatro relatórios JSON e os quatro CSVs por imagem em `metrics/`
são versionados. O ZIP completo permanece no Google Drive porque também contém
milhares de arquivos de predição YOLO que não são necessários para conferir os
resultados consolidados.

SHA-256 do ZIP completo `e3_item_1_1_evidencias.zip`:

```text
a7a39d651d485fc22c46315067afb7561b8ba5109cebe92cb5bb36a58391a268
```
