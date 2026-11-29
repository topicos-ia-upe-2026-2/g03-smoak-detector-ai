# Roteiro de apresentação — E3

## 1. Problema e objetivo

- detectar indícios visuais de fumaça e fogo em imagens;
- transformar o pipeline experimental da E2 em uma aplicação demonstrável;
- investigar se liberar todas as camadas do YOLOv7 melhora o modelo parcialmente
  congelado.

## 2. Dados e integridade

- D-Fire com 21.527 imagens nas três partições;
- 14.122 imagens de treino, 3.099 de validação e 4.306 de teste;
- limpeza de 397 caixas inválidas identificadas na E2;
- 26.539 caixas válidas após a preparação;
- auditoria da E3 ampliada com SHA-256, IDs, duplicatas, classes e exemplos
  anotados;
- teste mantido separado da escolha do modelo.

## 3. Modelos executados

### Modelo A

- YOLOv7 P5;
- pesos iniciais `yolov7_training.pt`;
- dez épocas;
- `freeze=50`;
- checkpoint utilizado na aplicação local.

### Modelo B

- mesma arquitetura, dados, resolução, batch e pesos iniciais;
- dez épocas;
- `freeze=0`;
- `seed=42`;
- treinamento concluído e checkpoint persistido no Google Drive.

O Modelo C gradual foi retirado do escopo para concentrar o recurso disponível
na comparação A × B.

## 4. Aplicação entregue

- execução local em Gradio;
- entrada JPG ou PNG;
- confiança ajustável;
- caixas e classes de fumaça e fogo;
- alerta orientado à revisão humana;
- imagem e CSV para download;
- sem banco de dados e sem histórico automático;
- CPU como fallback quando CUDA não está disponível.

Demonstração sugerida: usar uma imagem com fogo e fumaça, mostrar a alteração do
limiar e baixar o resultado anotado.

## 5. Resultado e limitação

- o Modelo B terminou o treinamento;
- a infraestrutura de avaliação por caixas e presença na imagem foi
  implementada;
- o Colab bloqueou novas conexões com GPU antes da comparação final A × B;
- sem validação comparável, nenhum vencedor foi declarado;
- o teste final não foi usado para contornar a validação;
- a aplicação permaneceu com A por continuidade da demonstração, não por prova
  de superioridade.

Essa decisão preserva a separação metodológica entre validação e teste e evita
apresentar métricas não medidas.

## 6. Próximos passos

1. concluir a validação completa A × B;
2. selecionar o limiar na validação;
3. executar o teste uma única vez no vencedor;
4. repetir A e B com sementes 42, 43 e 44;
5. analisar falsos positivos e falsos negativos;
6. testar FireNet para presença de fogo;
7. testar uma variante RGB de SmokeNet;
8. considerar U-Net somente com máscaras revisadas manualmente.

## Frases que devem ser evitadas

- “O Modelo A é melhor que o B”: a comparação final não terminou.
- “O B teve métricas superiores”: nenhuma métrica comparável foi obtida.
- “Foram usadas 21 mil imagens no treino”: foram usadas 14.122 no treino; as
  demais foram preservadas para validação e teste.
- “O sistema detecta incêndios”: o protótipo detecta indícios visuais e exige
  revisão humana.
