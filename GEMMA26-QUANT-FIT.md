# Gemma 4 26B-A4B pela web: quantização e qualidade

Usamos como fonte o GGUF QAT Q4_0 publicado pelo Google, revisão
`d1c082be9cf3c8a514acf63b8761f4b41935842e`. Os bytes originais são
verificados por SHA-256 e requantizados direto na RAM; nenhum arquivo
de pesos é gravado no SSD. O híbrido não elimina especialistas: mantém
os 128 por camada, preserva atenção e embeddings QAT e converte as
projeções dos especialistas para TQ1_0/Q2_0 com escalas ajustadas.

## Resultados observados na CPU da nuvem

| Variante | TTFT | Prefill | Decode | Pico estimado | Qualidade |
|---|---|---|---|---|---|
| Compacta ajustada | 1,70 / 2,64 s | 1,69 / 2,64 s | 22,12 / 20,47 tok/s | 6,35 GB | Falhou nos turnos e em 2 + 2 |
| Híbrida | 1,46 / 3,20 s | 1,46 / 3,19 s | 16,47 / 14,60 tok/s | 7,35 GB | Dois turnos úteis, 5/5 no gate, 2 + 2 correto |

Inicialização híbrida: 482,59 s; 481,57 s de leitura + conversão.
Peso híbrido anônimo em RAM: 6.945.649.664 B; pico de RSS do backend
7.316.381.696 B. Zero swap, zero arquivo persistente de pesos.
O pico estimado inclui o arquivo anônimo mesmo se parcial no RSS, mais
o RSS anônimo/de arquivos do servidor e o processo do cliente.
A variante híbrida não atingiu o teto de 6 GB.

Na auditoria, as escalas TQ1 ajustadas reduziram o erro quadrático em
67,5–70,5% sobre 12 fatias QAT de três camadas. O padding sem mudar a
precisão não alterou o FFN medido em cinco experts. Em 512 casos por
formato, o produto escalar Zen 4 do backend variou do produto
dequantizado no máximo cerca de 1,25e-5, incluindo escala negativa Q2.
Esses testes não substituem dois turnos reais e um gate de conteúdo.
A execução compacta mostrou que menor erro de pesos não garante chat.

A gravação do híbrido foi preservada no chat. As métricas acima foram
observadas na execução original; o computador reiniciou e os logs
brutos locais dessa execução não puderam ser recuperados. O código foi
recomposto a partir do benchmark publicado anteriormente e dos deltas
do experimento, sem repetir a geração completa.

## Para reproduzir

Linux x86-64, sem swap, llama.cpp b13046 (commit `90cbf22e9`), seu
`libggml-base.so` ao lado do binário. Esta é uma revisão experimental.

```sh
mkdir -p .tmp
cc -O3 -march=x86-64-v3 -shared -fPIC tq1_fit.c -o .tmp/tq_fit.so
IW_TQ1_FIT_LIB="$PWD/.tmp/tq_fit.so" python3 official26_web_transcode.py \
  --plan --hybrid --library /caminho/libggml-base.so
IW_TQ1_FIT_LIB="$PWD/.tmp/tq_fit.so" python3 bench_web_chat.py .tmp/new-hybrid \
  --profile gemma-26b-google-experimental --google-hybrid --threads 6 \
  --tokens 128 --backend /caminho/llama-server
```

O gate em inglês usa aritmética, leitura e continuação de contexto,
persistência antes de HTTP 202 e idempotência de pagamentos. Use os
turnos livres do benchmark para complementar as respostas fechadas.
