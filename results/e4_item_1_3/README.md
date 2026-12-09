# E4 — painéis de acertos e erros

Esta pasta preserva as evidências visuais do Modelo A (`freeze=50`) sobre a
partição de teste do D-Fire. Os painéis foram gerados por
[`scripts/generate_error_panels.py`](../../scripts/generate_error_panels.py) a
partir das predições completas produzidas no item 1.1.

## Condições

- partição: `test`, com 4.306 imagens;
- modelo: A, YOLOv7 treinado por 10 épocas com `freeze=50`;
- limiar de fumaça: `0,191284`, escolhido na validação;
- limiar de fogo: `0,267090`, escolhido na validação;
- quatro exemplos por painel;
- verde: caixa de referência do D-Fire;
- vermelho: predição da classe avaliada com confiança igual ou superior ao
  limiar;
- seleção automática pelos escores, seguida de revisão visual humana.

## Arquivos

- `01_acerto_fumaca.png` e `02_acerto_fogo.png`: verdadeiros positivos;
- `03_falso_positivo_fumaca.png` e `04_falso_positivo_fogo.png`: falsos
  positivos;
- `05_falso_negativo_fumaca.png` e `06_falso_negativo_fogo.png`: falsos
  negativos;
- `panels_manifest.json`: imagens, classes, escores, limiares e painel de
  destino.

## Interpretação

Os falsos positivos revelam sensibilidade a nuvens, brilho solar, iluminação
noturna e regiões com aparência semelhante a fumaça ou fogo. Há também casos
visualmente ambíguos em que existe um indício plausível, mas a classe não está
presente no rótulo de referência. Os falsos negativos mostram maior dificuldade
com fumaça fina/distante e focos de fogo pequenos ou distantes.

Esses exemplos não alteram as métricas calculadas no item 1.1. Eles servem para
explicar qualitativamente os tipos de erro e reforçam que o protótipo requer
revisão humana e não substitui sensores ou procedimentos de emergência.
