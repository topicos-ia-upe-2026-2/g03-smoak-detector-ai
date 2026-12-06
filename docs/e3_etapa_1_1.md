# E3 — execução do item 1.1

Este procedimento gera as métricas reais dos modelos A e B, sem usar as três
imagens simuladas do notebook `Untitled4.ipynb`.

## O que o script comprova

- validação com exatamente 3.099 imagens;
- teste com exatamente 4.306 imagens;
- modelos A e B avaliados a 640 × 640;
- chamada explícita de `test.py --task val` e `test.py --task test`;
- predições preservadas com `--save-txt --save-conf`;
- limiar escolhido por F1 na validação e reutilizado no teste;
- logs, configuração, hashes dos checkpoints e resumos em CSV e JSON.

O script interrompe a execução se encontrar outra quantidade de imagens. A
opção `--allow-unexpected-counts` existe apenas para testes parciais e o seu
resultado não deve ser apresentado como avaliação final.

## Opção recomendada: Kaggle com GPU gratuita

1. Crie um notebook Kaggle e ative `Accelerator > GPU`.
2. Adicione o dataset D-Fire e os dois checkpoints como dados privados do
   notebook.
3. Clone a branch que contém `scripts/evaluate_e3.py` e prepare o YOLOv7:

   ```bash
   !git clone -b delivery-e3 https://github.com/topicos-ia-upe-2026-2/g03-smoak-detector-ai.git
   %cd g03-smoak-detector-ai
   !pip install -r requirements-colab.txt
   !python scripts/setup_yolov7.py
   ```

4. Descubra os caminhos reais dos arquivos adicionados:

   ```bash
   !find /kaggle/input -type f \( -name "*.pt" -o -name "dfire.yaml" \) | sort
   !find /kaggle/input -type d -path "*/val/images" | sort
   ```

5. Execute a avaliação, substituindo os quatro caminhos marcados:

   ```bash
   !python scripts/evaluate_e3.py \
     --dataset-root "/kaggle/input/SEU-DATASET/dfire_clean" \
     --data-yaml "/kaggle/input/SEU-DATASET/dfire.yaml" \
     --model-a "/kaggle/input/SEUS-PESOS/smoak_detector_best.pt" \
     --model-b "/kaggle/input/SEUS-PESOS/modelo_b_best.pt" \
     --device 0 \
     --batch-size 8 \
     --output "/kaggle/working/e3_item_1_1"
   ```

6. Se uma etapa já tiver terminado e a sessão cair depois, restaure
   `/kaggle/working/e3_item_1_1` a partir de uma versão salva do notebook ou de
   um dataset de saída e execute o mesmo comando com `--reuse-predictions`. O
   script só reutiliza uma etapa que possua `prediction_complete.json`; uma
   etapa interrompida é executada novamente para não tratar predições ausentes
   como negativos.
7. Ao terminar, baixe a pasta compactada:

   ```bash
   !zip -qr /kaggle/working/e3_item_1_1.zip /kaggle/working/e3_item_1_1
   ```

## Alternativa: computador local em CPU

Prepare o ambiente conforme o README e coloque os dois checkpoints em uma
pasta local. No PowerShell, a partir da raiz do projeto:

```powershell
python scripts/setup_yolov7.py
python scripts/evaluate_e3.py `
  --dataset-root "D:\caminho\dfire_clean" `
  --data-yaml "D:\caminho\dfire.yaml" `
  --model-a "D:\caminho\smoak_detector_best.pt" `
  --model-b "D:\caminho\modelo_b_best.pt" `
  --device cpu `
  --batch-size 2
```

CPU atende ao requisito de baixo custo, mas pode levar muitas horas. O
processo grava um log após cada linha produzida pelo YOLOv7; fechar o terminal
interrompe a avaliação.

## Arquivos a preservar

Ao final, a pasta `results/e3_item_1_1/` deve conter:

```text
run_config.json
summary.csv
summary.json
logs/
metrics/modelo_a/image_level_val.json
metrics/modelo_a/image_level_test.json
metrics/modelo_b/image_level_val.json
metrics/modelo_b/image_level_test.json
yolo/modelo_a-val/labels/
yolo/modelo_a-val/prediction_complete.json
yolo/modelo_a-test/labels/
yolo/modelo_b-val/labels/
yolo/modelo_b-test/labels/
```

Confira em `run_config.json` as contagens 3.099 e 4.306. Os números de
`summary.csv` são as métricas que devem ir para o README e a apresentação.
