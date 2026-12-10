# Servir Gemma 4 26B-A4B BF16 com pesos pela web

O servidor carrega metadados e a estrutura do modelo uma vez e mantém
os pesos acessados num cache limitado em RAM. Partes que não couberam
continuam vindo do Hugging Face por HTTP Range. Cada solicitação inicia
um novo contexto (novo cache KV); só os pesos são compartilhados.
Os dois caches são coisas diferentes.

## Rodar

Na raiz do repo, com Linux e as dependências de [GEMMA4-MOE.md](GEMMA4-MOE.md):

```sh
mkdir -p .tmp .hf .cache
TMPDIR="$PWD/.tmp" HF_HOME="$PWD/.hf" XDG_CACHE_HOME="$PWD/.cache" \
  OMP_NUM_THREADS=4 python -u serve_moe.py --port 8080
```

Ouvindo apenas em `127.0.0.1`, atende uma inferência por vez. Outro pedido
recebe 503 enquanto está ocupado. Não é um serviço público ou compatível
com a API OpenAI. Comece com uma solicitação e um contexto curtos.

```sh
curl -s http://127.0.0.1:8080/health
curl -sN http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","raw_prompt":true,"max_new_tokens":2,"stream":true}'
```

O stream NDJSON expõe eventos `token` à medida que saem e um `done` com
o texto e as métricas. Sem `stream`, devolve um único JSON no final.
`raw_prompt` serve para benchmarks; para usar o template de conversa,
omita-o. Se uma inferência falhar, o processo responde que precisa ser
reiniciado em vez de reaproveitar estado interno potencialmente incompleto.

O orçamento padrão de pesos é **2,5 GiB**: 1.408 MiB para a projeção
de saída, 640 MiB para outros pesos comuns e 512 MiB para especialistas.
O limite não descreve o RSS total. Deixe margem para buffers, KV,
bibliotecas, processos do sistema e, se aplicável, GPU integrada.

A projeção de saída é usada em todos os tokens. Mantê-la separada evita
que pesos lidos nas camadas anteriores ocupem o lugar dela no cache.
No carregamento inicial, duas filas são limitadas independentemente:
a janela de especialistas e a janela de páginas da projeção. A leitura
de projeção usa páginas de 8.192 linhas por padrão; se a primeira
tentativa direta falhar, a próxima refaz a resolução da URL no Hub.

## Benchmark

```sh
python bench_serve_moe.py .tmp/server-6gb
python verify_serve_moe.py .tmp/server-6gb
```

O benchmark inicia um processo novo, envia dois pedidos ao mesmo PID,
mede o RSS pelo kernel e aborta se observar processo acima de 4,5 GB
decimais ou swap. O alvo é deixar 1,5 GB dos 6 GB decimais para o sistema;
não é uma VM de 6 GB nem uma garantia para outros processos ou contextos.

- **Startup:** importações, metadados, cabeçalhos e construção do modelo.
- **TTFT do cliente:** do POST ao primeiro evento de token recebido; não
  inclui inicialização, medida separadamente.
- **Prefill:** primeira chamada ao modelo, incluindo leituras de pesos
  e cabeça de saída. A taxa é número de tokens do prompt / esse tempo.
- **Decode tok/s:** tokens gerados depois do primeiro / tempo entre o
  primeiro e o último. Dois tokens gerados dão só um intervalo de decode.
- **Bytes HTTP:** ranges de pesos aceitos, não cabeçalhos TLS/TCP e nem
  bytes descartados durante tentativas incompletas.
- **Cache hit bytes:** soma de leituras satisfeitas pela RAM no pedido;
  uma página pode contar mais de uma vez, sem duplicar RAM residente.

## Medição no checkpoint oficial

Gemma 4 26B-A4B oficial em BF16, CPU da nuvem, quatro threads de cálculo,
oito leitores HTTP. Dois pedidos sequenciais no mesmo PID. Prompt
bruto `Hello` (1 token de entrada), 2 tokens gerados por pedido, ambos
9259. São amostras curtas, não uma medição sustentada de conversa.

| Pedido | TTFT cliente | Prefill | Prefill tok/s | Decode tok/s | HTTP no pedido | Tempo total |
|---|---:|---:|---:|---:|---:|---:|
| Frio (cache vazio) | 182,3 s | 182,2 s | 0,0055 | 0,0097 | 12,62 GB | 285,7 s |
| Quente (mesmo processo) | 90,3 s | 90,3 s | 0,0111 | 0,0106 | 9,94 GB | 184,8 s |

Inicialização separada: **21,6 s**.
Pico de RSS do processo: **4,00 GB (3,72 GiB)**,
sem swap e sem arquivo de pesos. O cache reteve
**2,491 GiB** de payload.

O segundo pedido transferiu **21,2% menos** dados. A projeção
reaproveitou **2,95 GB** ao
longo dos dois tokens. Esses bytes são reutilizações, não RAM adicional.
O verificador reconciliou os ranges com as rotas dos especialistas e
os tokens recebidos pelo cliente. O teste reduzido confirmou que
desabilitar o cache da projeção faz a checagem de tráfego quente falhar.

Dados estruturados: [benchmarks/gemma4-moe-server-6gb.json](benchmarks/gemma4-moe-server-6gb.json).
