# E4 — acompanhamento do item 1.3

## Situação

O item foi encerrado no escopo atual. A validação com usuários não foi
executada; essa ausência é documentada como limitação e nenhum resultado foi
simulado.

- [x] Quatro imagens de exemplo com licença verificada selecionadas e
  vinculadas ao componente `gr.Examples`.
- [x] Script reproduzível para gerar seis painéis: acertos, falsos positivos e
  falsos negativos de fumaça e fogo.
- [x] Executar o script com o D-Fire e copiar os seis painéis finais para
  `results/e4_item_1_3/panels/`.
- [x] Revisar visualmente os painéis e registrar as limitações observadas.
- [x] Protocolo de validação de uso preparado.
- [ ] Conduzir o teste com uma a três pessoas e preencher os resultados reais.
- [x] Tag histórica local `e3` criada no commit final da E3 (`1be20ac`).
- [ ] Publicar a tag no GitHub com `git push origin e3`.

## Gerar os painéis no Colab

Após montar o Drive e restaurar `/content/dfire_clean`, execute no repositório:

```python
import subprocess
import sys

PROJECT = "/content/smoak-detector-ia-e4"
DATASET_ROOT = "/content/dfire_clean"  # ajuste se o ZIP foi restaurado em outra pasta
RESULTS = "/content/drive/MyDrive/smoak-detector-ia/results/e3_item_1_1"

subprocess.run([
    sys.executable,
    f"{PROJECT}/scripts/generate_error_panels.py",
    "--dataset-root", DATASET_ROOT,
    "--split", "test",
    "--metrics-csv", f"{RESULTS}/metrics/modelo_a/image_level_test.csv",
    "--validation-report", f"{RESULTS}/metrics/modelo_a/image_level_val.json",
    "--predictions", f"{RESULTS}/yolo/modelo_a-test/labels",
    "--output", f"{RESULTS}/panels",
    "--examples-per-panel", "4",
], check=True)
```

O arquivo `panels_manifest.json` registra os nomes, classes, escores e limiares
das imagens selecionadas. Ao terminar, baixe ou envie a pasta `panels/` para
que os arquivos sejam incorporados ao repositório.

Os painéis desenham em vermelho somente as caixas da classe analisada cuja
confiança alcança o limiar escolhido na validação. Caixas abaixo do limiar não
participam do alerta e, portanto, não são exibidas.

## Revisão visual obrigatória

O script encontra os erros pela comparação entre rótulo e escore, mas não
consegue afirmar sozinho a causa visual. Antes de publicar os painéis:

1. confirme se os falsos positivos mostram casos úteis, como neblina, nuvem,
   pôr do sol, luz ou reflexo;
2. confirme se os falsos negativos incluem fumaça fina/distante ou fogo
   pequeno/distante;
3. registre a interpretação humana na legenda sem alterar o rótulo original;
4. se um painel não representar esses casos, substitua a imagem por outra da
   mesma categoria registrada no CSV e mantenha a evidência no manifesto.

## Resultado incorporado

Os seis painéis corrigidos foram revisados e estão em
[`results/e4_item_1_3/panels/`](../results/e4_item_1_3/panels/). A revisão
confirmou:

- acertos claros para fumaça extensa e fogo visível, inclusive em cenas
  noturnas;
- falsos positivos associados a nuvens, brilho solar, iluminação noturna e
  cenas ambíguas;
- falsos negativos com fumaça fina ou distante e fogo pequeno/distante;
- ausência das caixas de confiança abaixo do limiar, que não participam da
  decisão de alerta.

O Colab usado para executar o gerador é operacional e temporário. Ele não é
parte do entregável; somente os painéis, o manifesto, o script reproduzível e
esta documentação são versionados.

## Limitação pendente

O protocolo em [`e4_validacao_uso.md`](e4_validacao_uso.md) foi preparado, mas
não aplicado nesta entrega. Portanto, não há evidência de tempo de tarefa,
compreensão dos alertas ou percepção de utilidade por representantes do
público-alvo. Essa lacuna deve ser considerada na avaliação do protótipo e pode
ser tratada em uma continuação futura.
