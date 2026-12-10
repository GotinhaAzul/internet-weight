# Gemma 4 26B-A4B BF16 pela web

Para manter o cache entre pedidos, veja o [servidor persistente e as medições](GEMMA4-SERVER.md).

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

## Otimizações medidas no primeiro token

O modo rápido combina:

- Um único Range para cada cabeçalho fixado pelo SHA-256, com os dois pedidos em paralelo.
- Fila contínua de páginas dos especialistas, sem trocar a ordem de acumulação BF16.
- Antecipação opcional da projeção de saída em RAM, sem gravar pesos. O orçamento limita o payload antecipado, não o pico total do processo.

Processos novos e sequenciais na mesma sessão de teste; prompts e token de saída iguais.
O checkpoint inteiro não foi baixado. A verificação reconciliou as 480 faixas de especialistas em cada execução válida.

| Perfil | Primeiro token | Pico de RAM do processo | Espera da projeção |
|---|---:|---:|---:|
| `baseline` | 198,99 s | 1,61 GiB | 27,27 s |
| `pipeline-8` | 178,37 s | 2,15 GiB | 13,83 s |
| `pipeline-12` | 211,58 s | 2,24 GiB | 23,72 s |
| `light-8` | 181,35 s | 1,59 GiB | 27,28 s |

Subir de 8 para 12 workers piorou o total nesta rodada. A espera por pesos densos subiu de 21,16 s para 52,50 s, embora a espera pelos especialistas tenha caído.

O mais rápido **nesta sessão** foi `pipeline-8`. A run histórica de 151,98 s ocorreu em outra sessão, com comportamento de rede diferente.
Não extrapole os tempos para outros links ou para uma conversa. Não foi demonstrado um teto de banda físico.

```sh
python bench_moe.py results-moe baseline pipeline-8 pipeline-12 light-8
```

Os resultados estão em [benchmarks/gemma4-moe-cold.json](benchmarks/gemma4-moe-cold.json).

## Medir a geração depois do primeiro token

```sh
mkdir -p .tmp .hf .cache
TMPDIR="$PWD/.tmp" HF_HOME="$PWD/.hf" XDG_CACHE_HOME="$PWD/.cache" \
  python bench_moe.py results-decode --tokens 3 light-8 decode-common
python validate_moe_trace.py results-decode/02-decode-common/trace.jsonl results-decode/verified.json
```

`decode_tokens_s` divide os tokens *depois* do primeiro pelo tempo
entre o primeiro e o último; em uma geração de um token, o valor é nulo.
O trace inclui tempo, bytes HTTP aceitos, quantidade de ranges e bytes de
cache por intervalo. `checkpoint_bytes` no resumo do CLI é tráfego HTTP,
não o tamanho completo dos shards; no evento final do trace o tamanho
completo é separado de `http_bytes`.

`--moe-common-cache-mib 4608` limita o cache de pesos comuns a 4,5 GiB de
payload em RAM. Pesos não são escritos em disco e o cache é descartado no
fim do processo. Sem a opção, o cache padrão não muda; ao combinar com
`--ram-cache-mib`, esse segundo orçamento é só para especialistas.
O limite não inclui buffers de leitura, KV, Python ou PyTorch. O perfil
`decode-common-experts` adiciona 1 GiB para avaliar se os especialistas
selecionados voltam a ser usados em tokens posteriores.

Para medir outras entradas, passe `--prompt 'The capital of France is'`.
Compare os mesmos prompts e o mesmo limite de saída em todos os perfis.
`decode-common-experts-full` reserva 2,75 GiB adicionais para especialistas
e deve ser executado só quando houver RAM acima dos dois limites somados.
O desempenho com roteamento repetido não representa prompts diversos;
confira os IDs gerados e a quantidade de páginas que realmente voltou a ser usada.

## Resultados no checkpoint oficial (BF16, CPU)

Prompt bruto `Hello`, 3 tokens de saída, todos ID 9259. Cada perfil começou
com um processo novo. CPU AMD EPYC 9V74 na nuvem, 4 threads de cálculo, 8
workers HTTP. Nenhum arquivo de pesos foi escrito. GiB mede RSS do
processo; GB mede payload HTTP aceito, excluindo reenvios incompletos.

| Perfil | Primeiro token | Intervalos após o primeiro | Decode tok/s | GB por intervalo de decode | Pico de RSS |
|---|---:|---:|---:|---:|---:|
| Sem cache* | 319,6 s | 282,6 / 160,8 s | 0,0045 | 7,65 / 7,65 | 1,64 GiB |
| Só pesos comuns* | 295,9 s | 90,3 / 91,5 s | 0,0110 | 2,85 / 2,85 | 5,32 GiB |
| 4,5 GiB comuns + 1 GiB especialistas | 176,6 s | 39,9 / 39,4 s | 0,0252 | 1,78 / 1,80 | 6,22 GiB |
| 2,75 GiB comuns + 2,75 GiB especialistas (2 páginas de saída) | 241,8 s | 112,1 / 157,0 s | 0,0074 | 1,89 / 1,93 | 6,27 GiB |

*Os dois perfis exploratórios se sobrepuseram na rede. Os bytes e os IDs
são diretamente verificáveis; a diferença no tempo não isola o efeito do
cache. A execução com cache só de comuns registrou todos os tokens e
completou o trace, mas falhou ao formatar o resumo final no CLI. O erro
foi corrigido antes dos perfis seguintes, que tiveram orçamento igual e
foram iniciados em sequência.

A faixa do segundo token repetiu todos os especialistas do primeiro, e o
terceiro reutilizou 98,75% dos bytes de especialistas do segundo. É um
teste de repetição, não uma estimativa de velocidade para conversas.

O cache maior foi encerrado com SIGKILL antes do primeiro token. Com
cache total de 5,5 GiB priorizando especialistas, oito páginas de saída
simultâneas também fizeram o processo ser encerrado. Esse orçamento não
inclui buffers temporários. `--moe-head-inflight 2` limita a janela de
leitura sob demanda sem reduzir os oito workers dos especialistas.
O prefetch da saída continua com seu próprio limite.

Dados: [benchmarks/gemma4-moe-decode.json](benchmarks/gemma4-moe-decode.json).
