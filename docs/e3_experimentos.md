# E3 — protocolo de experimentos

## Objetivo

Confirmar, em condições controladas, o efeito do congelamento de camadas no
YOLOv7 comparando o modelo A (`freeze=50`) com o modelo B (`freeze=0`) e separar
a avaliação de localização por caixas da avaliação de presença de fumaça e
fogo por imagem. O descongelamento gradual fica como experimento opcional.

## Integridade dos dados

A auditoria da E3 deve ser executada antes dos treinamentos. Ela registra:

- classes `0 = fumaça` e `1 = fogo`;
- quantidade de imagens e caixas por partição;
- caixas inválidas, rótulos ausentes e IDs inesperados;
- hashes SHA-256 e duplicatas dentro ou entre partições;
- comparação dos IDs com `train.txt`, `val.txt` e `test.txt` oficiais, quando
  essas listas forem disponibilizadas;
- exemplos anotados de fumaça, fogo, ambas as classes e negativos.

Os artefatos ficam em
`MyDrive/smoak-detector-ia/audits/e3_full_dataset`. Uma divergência impede o
treinamento até que sua causa seja explicada ou corrigida.

## Primeira rodada

Todas as configurações usam resolução 640, batch 8, os mesmos dados e o mesmo
commit do YOLOv7 (`a207844b1ce82d204ab36d87d496728d3d2348e7`). Se faltar
memória, o batch pode ser reduzido para 4, mas a alteração deve valer para as
configurações comparadas.

| Experimento | Inicialização | Épocas | Freeze | Semente |
|---|---|---:|---:|---:|
| baseline_freeze50 | yolov7_training.pt | 10 | 50 | execução preservada |
| finetuning_freeze0 | yolov7_training.pt | 10 | 0 | 42 |
| gradual, fase 1 (opcional) | yolov7_training.pt | 5 | 50 | 42 |
| gradual, fase 2 (opcional) | melhor peso da fase 1 | 5 | 0 | 42 |

Se for executado futuramente, o gradual possui dez épocas no total. A segunda fase é uma nova execução,
inicializada pelo melhor checkpoint da primeira, porque `--resume` preservaria
a configuração anterior de congelamento.

## Avaliação

1. Executar os três checkpoints em `val` com `--task val`.
2. Registrar `AP@0.50` e `AP@0.50:0.95` por classe exibidos pelo YOLOv7.
3. Salvar predições com `--save-txt --save-conf`.
4. Para cada classe, usar a maior confiança das caixas como escore da imagem.
5. Escolher em `val` o limiar que maximiza F1.
6. Escolher o modelo antes de acessar `test`.
7. Executar o escolhido com `--task test` e reutilizar os limiares de `val`.

O relatório por imagem contém AP, precisão, recall, F1 e percentual de imagens
negativas que geraram alerta. Essas métricas não devem ser chamadas de mAP de
localização.

## Repetições

Depois da primeira rodada, as duas melhores configurações devem ser repetidas
com sementes 42, 43 e 44. Reportar média e desvio-padrão. O notebook altera de
forma explícita a semente fixa do YOLOv7 e registra o valor na configuração de
cada execução.

## Artefatos que devem ser preservados

- `experiment_config.json` de cada execução;
- `best.pt` e `last.pt`;
- resultados de validação e teste;
- predições por imagem;
- limiares selecionados na validação;
- exemplos de falsos positivos e falsos negativos;
- saída da auditoria.

## FireNet e segmentação

O FireNet será executado depois do fechamento do YOLOv7, usando a tarefa
binária `fogo`/`não fogo` e os mesmos splits. Imagens somente com fumaça serão
negativas para fogo. U-Net permanece condicionado à criação de máscaras de
referência revisadas manualmente; sem elas, a segmentação será apenas
exploratória.
