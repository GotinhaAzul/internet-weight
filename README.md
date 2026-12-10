# internet-weight

**Os pesos vêm da web. Os tokens são gerados no próprio computador.**

Este projeto testa uma ideia: dá para gerar texto com um modelo maior que o
espaço que ele ocupa na RAM durante a execução? No nosso teste, o
**Qwen4-35B-A3B** gerou quatro tokens na CPU sem carregar o modelo inteiro
na RAM e sem salvar um arquivo de pesos.

> **É uma prova de conceito, não um substituto para o streaming via SSD.**
> Se você pode guardar o modelo localmente, prefira o SSD: ele funciona
> offline e não depende da latência, da conexão ou dos limites de requisição
> de um servidor remoto. Este experimento explora o que acontece quando
> os pesos ficam hospedados na web.

## Como funciona

1. O programa traz para a RAM os pesos compartilhados e outros blocos que
   precisam ficar disponíveis durante toda a execução.
2. A cada camada paginada, o Qwen escolhe quais partes especializadas do
   modelo (os *experts*) vai usar. Se um expert não está no cache da RAM,
   o programa pede à hospedagem apenas o intervalo de bytes necessário
   (`HTTP Range`).
3. A CPU usa esses pesos para calcular os próximos tokens. A hospedagem
   entrega bytes do modelo; ela não recebe o prompt nem calcula a resposta.

## O que o teste mostrou

| Qwen4-35B-A3B IQ2_S, CPU em uma VM Linux | Resultado |
| --- | --- |
| Pico estimado de memória | **5,33 GiB** (5,72 GB) |
| Da tecla **R** ao primeiro token | **2 min 54 s** |
| Do primeiro token em diante | **18,5 s por token**, em média |
| Prompt → 4 tokens | `The capital of France is` → ` Paris. The capital` |
| Arquivo GGUF de pesos no disco / swap | Nenhum |

Foi um teste curto, com contexto de 256 tokens. **Não é velocidade de chat
nem validação em uma máquina física com 6 GB de RAM.**

[Reproduzir o Qwen no terminal e conferir os dados](experiments/qwen4-web/README.md) ·
[Outros modos e experimentos com Gemma](GUIDE.md)
