# E4 — evidências e controle de versão

Esta pasta reúne as evidências recuperadas para o item 2.1 sem repetir
treinamento ou inventar saídas de notebook.

## Evidências preservadas

- `modelo_b_training/experiment_config.json`: configuração resumida do treino;
- `modelo_b_training/opt.yaml`: opções efetivamente registradas pelo YOLOv7;
- `modelo_b_training/hyp.yaml`: hiperparâmetros efetivamente registrados;
- `modelo_b_training/results.txt`: métricas das dez épocas do Modelo B;
- `evidence_manifest.json`: inventário SHA-256 dos notebooks e artefatos
  pequenos preservados no repositório.

Os logs completos da avaliação A × B e os CSVs de presença por imagem ficam em
[`../e3_item_1_1/`](../e3_item_1_1/README.md), próximos aos relatórios que eles
sustentam.

## Origem

Os quatro arquivos do treinamento B foram recuperados da pasta persistente do
Google Drive:

```text
MyDrive/smoak-detector-ia/runs/e3_freeze0_seed42/
```

Os logs e CSVs vieram do ZIP original `e3_item_1_1_evidencias.zip`, cuja
integridade já está registrada no README do item 1.1.

## Limitações da recuperação

- não foi encontrado `train.log` separado;
- a pasta original de treinamento do Modelo A não foi localizada no Drive;
- os quatro notebooks versionados são fontes reproduzíveis, mas não preservam
  `execution_count` nem saídas de células;
- versões executadas ou HTMLs desses notebooks não foram localizados no Drive.

O arquivo executado `Untitled4.ipynb` foi localizado e inspecionado pelo ID do
Colab compartilhado anteriormente. Ele usa três imagens e predições simuladas,
além de conter células auxiliares de correção do repositório. Por isso, não foi
incluído como evidência experimental nem como entregável.

Essas ausências são mantidas explícitas. Os arquivos existentes não foram
reconstruídos a partir de métricas posteriores nem apresentados como se fossem
saídas originais de notebook.

## Atualizar o manifesto

```powershell
python scripts/audit_evidence.py
```

O manifesto é determinístico e pode ser regenerado depois de qualquer inclusão
de evidência.
