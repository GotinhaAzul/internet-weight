# internet-weight

Experimento de **inferência local com pesos buscados pela web**. O primeiro alvo é geração de texto com Gemma 4 E4B IT na CPU, sem colocar um checkpoint no disco ou na memória inteira do cliente.

```sh
python engine.py probe
```

O probe não precisa de dependências Python externas. Ele verifica a leitura de uma linha de embedding do checkpoint oficial. Para gerar tokens, instalar as dependências, medir memória e comparar com uma referência local independente, siga o [guia do experimento](EXPERIMENTO.md).

O [paper](paper.md) descreve a proposta mais ampla de paginação de pesos. Esta implementação é um experimento inicial para um modelo denso; não implementa cache de especialistas MoE.
