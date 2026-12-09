# E4 — acompanhamento do item 2.1

## Objetivo

Preservar evidências suficientes para conferir os experimentos sem depender da
sessão temporária do Colab e sem versionar datasets, checkpoints ou milhares de
predições individuais.

## Situação

- [x] Exceções de `.gitignore` para `results/**/*.csv` e `results/**/*.json`.
- [x] Oito logs completos da avaliação A × B recuperados e versionados.
- [x] Quatro CSVs de predições por imagem recuperados e versionados.
- [x] `results.txt`, `opt.yaml`, `hyp.yaml` e `experiment_config.json` reais do
  treinamento do Modelo B recuperados do Drive.
- [x] Manifesto determinístico com tamanho e SHA-256 dos artefatos.
- [x] Inventário automático de execução dos notebooks.
- [ ] Notebooks executados ou exportações HTML com saídas visíveis.
- [ ] Arquivos originais de treinamento do Modelo A além do checkpoint.

## Auditoria dos notebooks

Os quatro notebooks em `notebooks/` foram inspecionados. Todos têm código
versionado, mas nenhum preserva `execution_count` ou saídas de células. Eles
continuam úteis como receita reproduzível, porém não são tratados como prova de
execução.

O Colab auxiliar utilizado apenas para gerar os painéis do item 1.3 não faz
parte do entregável. O requisito aqui se refere às execuções experimentais que
originaram modelos e métricas.

## Recuperação realizada

O Google Drive foi pesquisado pelos nomes dos notebooks e pelos artefatos
`train.log`, `results.txt`, `opt.yaml` e pastas dos experimentos. Foram
localizados os resultados do Modelo B em:

```text
MyDrive/smoak-detector-ia/runs/e3_freeze0_seed42/dfire-freeze0/
```

Não foram localizados `train.log`, versões executadas dos notebooks ou a pasta
original do treinamento do Modelo A. Os logs A × B e CSVs por imagem foram
recuperados do ZIP original do item 1.1.

O Colab compartilhado `Untitled4.ipynb` foi localizado e inspecionado. Embora
tenha células executadas, sua avaliação usa somente três imagens e predições
simuladas. Ele também contém células auxiliares para editar arquivos do
repositório. Portanto, não comprova os experimentos reais e foi corretamente
excluído dos entregáveis e do manifesto de evidências.

## Verificação reproduzível

Execute:

```powershell
python scripts/audit_evidence.py
python -m unittest discover -s tests -v
```

O primeiro comando recria
[`evidence_manifest.json`](../results/e4_item_2_1/evidence_manifest.json) e o
segundo valida o gerador do manifesto e os demais componentes do projeto.

## Limitação metodológica

A evidência recuperada comprova a configuração e a progressão das dez épocas
do Modelo B e as avaliações completas dos Modelos A e B. Ela não substitui uma
versão executada dos notebooks nem comprova, por si só, todo o histórico do
treinamento do Modelo A. Essa lacuna permanece declarada para evitar atribuir a
arquivos reconstruídos o status de evidência original.

## Como fechar a pendência de notebooks

Se alguma execução experimental original ainda estiver disponível no histórico
do Colab, abra essa versão e use **Arquivo > Fazer download > Fazer download do
.ipynb**. Uma exportação HTML com as saídas visíveis também atende ao pedido do
professor. Preserve o arquivo sem limpar as saídas e sem executar células que
não pertenciam àquela sessão.

Se a versão original não estiver disponível, mantenha a limitação declarada.
Executar novamente hoje produziria uma nova execução, válida apenas se
identificada com nova data e novo ambiente; não deve ser apresentada como a
evidência histórica ausente.
