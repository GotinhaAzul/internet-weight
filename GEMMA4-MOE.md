# Gemma 4 26B-A4B BF16 pela web

Este modo roda o [checkpoint oficial](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
na revisão fixa, pela interface CLI. Lê os dois shards via HTTP Range,
sem montar nem persistir o checkpoint. Os pesos densos do passe continuam
necessários. Para cada camada, o próprio roteador escolhe os especialistas,
e a engine solicita só as linhas desses especialistas para os tokens do lote.

## Reproduzir uma geração fria na CPU

Instale as dependências normais do projeto e, no mesmo ambiente virtual,
instale `httpx` com HTTP/2. Use um diretório diferente a cada execução: o
rastreamento se recusa a sobrescrever o arquivo.

```sh
python -m pip install -r requirements.txt 'httpx[http2,socks]==0.28.1'
mkdir -p run-moe
IW_TELEMETRY=1 OMP_NUM_THREADS=4 python -u engine.py generate \
  --moe --moe-http2 --raw-prompt --prompt Hello --max-new-tokens 1 \
  --threads 4 --http-workers 8 --overlap-startup --prefetch-next-layer \
  --prefetch-depth 3 --decoder-page-mib 192 --head-page-rows 16384 --progress \
  --trace-jsonl run-moe/trace.jsonl \
  >run-moe/stdout.txt 2>run-moe/stderr.jsonl
python validate_moe_trace.py run-moe/trace.jsonl run-moe/summary.json
```

`Hello` com `--raw-prompt` reduz a prova a uma posição de entrada; a engine
registra os IDs efetivos na entrada e saída. Não mede qualidade de chat,
desempenho de prompts longos nem tokens/s sustentados. Mais tokens no prompt
podem ativar mais especialistas diferentes por camada.

- `trace.jsonl`: faixas exatas dos shards, latência por leitura, roteamento
  por camada e registros finais. Não inclui as URLs assinadas do CDN.
- `stderr.jsonl`: telemetria e mensagens diagnósticas do backend.
- `stdout.txt`: texto decodificado.
- `summary.json`: contadores derivados por reconciliação. Os bytes são de
  payload de pesos, não bytes de interface incluindo TCP, TLS, metadados e
  redirecionamentos. O pico de RSS é do processo de inferência.
- `python test_moe.py` faz o A/B local reduzido contra Transformers
  residente e verifica que o servidor HTTP não recebeu faixas de
  especialistas não selecionados.
