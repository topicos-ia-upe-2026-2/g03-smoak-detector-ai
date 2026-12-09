# E4 — evidências do item 1.2

## Publicação

Em 6 de dezembro de 2026, os checkpoints A e B foram configurados no Google
Drive como **Qualquer pessoa com o link — Leitor**, com descoberta em pesquisas
desabilitada. Nenhuma pasta ou outro arquivo do Drive foi publicado.

| Modelo | Link público | Tamanho | SHA-256 |
|---|---|---:|---|
| A — `freeze=50` | [smoak_detector_best.pt](https://drive.google.com/file/d/1bJBsSty3b996WmItd14JcutY8PolLFgr/view) | 74.786.433 bytes | `ed4120fa4e343fdb275ff5e5b9a737a62ebe2c01797f6ad2299b03907a083907` |
| B — `freeze=0` | [best.pt](https://drive.google.com/file/d/1gTHBbvvP1nuyPp6kghXbStnwFR4s8ZS_/view) | 74.785.217 bytes | `c48d5a79221c37a597a577455dcdcc0da7597e1d5665e53727c049e394b05f5f` |

Os hashes acima também foram confirmados pela API do Google Drive e são os
mesmos registrados durante a avaliação do item 1.1.

## Download seguro

O manifesto `weights/weights_manifest.json` registra ID, URL, destino, tamanho
e SHA-256. `scripts/download_weights.py` usa um arquivo temporário e só altera
o destino definitivo depois de validar tamanho e hash. Assim, falhas de rede ou
conteúdo corrompido não substituem um checkpoint existente.

```powershell
# Modelo A, usado pelo app
python scripts/download_weights.py

# Modelos A e B
python scripts/download_weights.py --all
```

O `app.py` executa a mesma validação antes de abrir a interface. Se o Modelo A
estiver ausente ou inválido, ele é baixado automaticamente.

## Verificação realizada

Os dois arquivos foram baixados pelo mesmo fluxo público utilizado pelo script,
sem reutilizar a sessão autenticada do Google Drive. O teste confirmou:

- tamanho exato dos dois arquivos;
- SHA-256 exato dos dois arquivos;
- preservação de um arquivo anterior quando o download de teste é corrompido;
- ausência de novo download quando o checkpoint existente já é íntegro.
