# Chat local com pesos vindos da web

Dois modos propositalmente separados:

- **Chat:** Gemma 4 **E2B Q4_0**, com pesos baixados em paralelo de
  um [GGUF fixado](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/blob/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf),
  verificados por tamanho e SHA-256, e mapeados da RAM pelo `llama-server`.
  A geração é local à máquina e não consulta a origem dos pesos por token.
- **Overflow experimental:** [Gemma 4 26B BF16](GEMMA4-SERVER.md),
  mantém parte dos pesos em RAM e busca faltas pela web durante a
  geração. Não é ainda rápido para conversar.

No modo chat, o custo da internet acontece no startup. O modelo inteiro
de **2,84 GB** fica num descritor anônimo Linux (`memfd`) até fechar o
servidor. Não é uma cache em disco nem um download persistente, mas
também não é streaming contínuo de um modelo maior que a RAM. O launcher
recusa swap ativo, pois páginas de `memfd` podem ir ao swap. Não muda
a configuração do sistema automaticamente. A origem e o SHA não são
recalculados por token: o memfd é selado antes de dar controle ao backend.

## Rodar em Linux

Use uma [build de llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
com suporte a Gemma 4. Foi usado o `llama-server` b13046
(`90cbf22e9`), CPU x86-64. Em uma instalação que deixe o binário no
`PATH`, `--backend` não é necessário:

```sh
python3 serve_web_chat.py --backend /caminho/llama-server --port 8080
```

O servidor escuta só em `127.0.0.1` e aceita a API de chat compatível
com OpenAI. Texto apenas, um slot, janela padrão de 2.048 tokens, quatro
threads e modo de raciocínio desativado para medir resposta visível.

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-web-chat","messages":[{"role":"user","content":"Explique uma fila durável em três passos."}],"stream":true}'
```

Deixe o processo aberto entre turnos. O cliente carrega a conversa
no campo `messages`; o modelo não é baixado de novo. Ao fechar o
servidor, os pesos somem. Reiniciá-lo exige outro download.
`--ranges 1` usa a leitura sequencial retomável; o padrão é quatro
leitores e 64 MiB por intervalo.

## Reproduzir as medidas

```sh
python3 test_web_gguf.py
python3 bench_web_chat.py .tmp/medicao-chat --backend /caminho/llama-server
```

O teste de integração rejeita uma resposta 206 corrompida antes de
entregar o memfd ao backend e valida que intervalos inteiros, fora de
ordem, reconstruam os bytes originais. O benchmark usa português,
um pedido inicial e uma continuação com o histórico, ambos via SSE.
TTFT interativo vai do POST ao primeiro fragmento de texto visível;
download e carregamento do servidor são reportados à parte. O monitor
aborta acima de 4,5 GB de RSS ou ao observar swap. Antes do mmap, o
payload de 2,84 GB do memfd não aparece no RSS do carregador Python;
o orçamento considera a alocação conhecida e o pico medido do backend
após o mmap. Isso não é uma máquina física ou VM de 6 GB.

## O que testar a seguir para um modelo maior

- **E4B Q4 com PLE na web.** O [GGUF oficial E4B Q4](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/blob/8903cb408c7df39cde2ed15fac397e6d7be92951/gemma-4-E4B-it-Q4_0.gguf)
  tem 4,59 GB. Inspecionando o diretório do GGUF, a tabela
  `per_layer_token_embd.weight` mede 1,585 GB e cada linha mede 6.048 B.
  Fora da tabela ficam 3,005 GB de payload. Isso sugere manter o núcleo
  em RAM e pedir só as páginas consultadas. O [llama.cpp já identifica os
  IDs antes de ler o tensor](https://github.com/ggml-org/llama.cpp/blob/758aae5ae0839f5fffb3aafc3bfa3c1da98269b0/src/models/gemma4.cpp).
  Falta implementar e validar o carregamento remoto, as hashes de
  páginas, o cache e o p95 de misses; não foi entregue como parte deste
  modo chat. Offsets das leituras de PLE podem revelar os IDs ao host
  dos pesos, ao contrário do download inicial fixo adotado pelo E2B.
- **26B Q4.** O [GGUF Q4_0 oficial do ggml-org](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/tree/main)
  mede 14,6 GB. A 1 Gbps, 5 tok/s deixa no máximo 25 MB de rede por token
  antes de computação e latência. Como referência externa, o autor do
  [edgeMoE](https://github.com/supastishn/edgeMoE#gemma-4-26b-a4b-q4_k_m-170-gb)
  mediu 144 MiB lidos por token e 4,1 tok/s com cache de 4.000 MiB,
  **de flash local**, não web e não sob teto de 6 GB. A hipótese de
  funcionar no 26B exige medir um conjunto quente com prompts variados,
  não presumir que o resultado com tokens repetidos se generalize.

## Resultados medidos

CPU AMD EPYC 9V74 (quatro threads), sem GPU, janela 2.048.
Dois turnos em português, com histórico reaproveitado no segundo.
Os números abaixo são do E2B Q4_0, **não** do 26B.

| Execução | Startup | Pico do processo | TTFT (1º / 2º turno) | Prefill (1º / 2º) | Decode (1º / 2º) | p95 entre fragmentos (1º / 2º) |
|---|---:|---:|---:|---:|---:|---:|
| 4 leitores, 64 tokens | 199,2 s | 4,08 GB | 0,309 / 0,411 s | 222,6 / 297,2 tok/s | 20,2 / 20,2 tok/s | 56,0 / 57,8 ms |
| 8 leitores, 128 tokens | 99,6 s | 4,08 GB | 0,235 / 0,587 s | 296,6 / 315,3 tok/s | 21,4 / 20,8 tok/s | 54,0 / 53,2 ms |

São duas execuções, não um teste controlado de concorrência HTTP.
A primeira compartilhou parte do link com uma carga exploratória.
Prefill conta apenas os tokens realmente processados (não os tokens KV
reutilizados). O p95 mede fragmentos visíveis no cliente SSE, não
intervalos de tokens que o backend não mostrou individualmente.
As respostas de desempenho têm limite de saída; a checagem independente
de aritmética retornou `4` sem depender de saída longa.

Dados: [benchmarks/gemma4-web-chat.json](benchmarks/gemma4-web-chat.json).
