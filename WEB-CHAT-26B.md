# Gemma 4 26B: prova de velocidade sem guardar pesos no SSD

Este perfil é experimental. Usa o [GGUF MAPLE IQ2_XXS de Aman Sachan](https://huggingface.co/AmSach/Gemma-4-26B-A4B-MAPLE-Sub5GB-GGUF/tree/a4a8e256ba7c0f605576163d9b807224bb0d5300).
É **um derivado podado do Gemma 4 26B-A4B**, não o checkpoint integral.
Só 48 dos 128 especialistas por camada foram mantidos, e o artefato tem
aproximadamente 10,95 bilhões de parâmetros físicos, segundo o autor.
A poda favorece tarefas técnicas em inglês; não assume qualidade em português.

O servidor baixa **4.745.987.168 bytes** da revisão fixada. Confere SHA-256,
sela o descritor anônimo de RAM e entrega o mesmo descritor ao llama.cpp.
O launcher recusa swap ativo. O backend roda em CPU e cada pedido lê os
pesos já residentes, sem baixar pesos a cada token. Um reinício do servidor
exige novo download.

## Teste reproduzível

Linux, llama.cpp b13046 (commit `90cbf22e9`), CPU, seis threads, contexto de 512
tokens, um slot, sem raciocínio, sem GPU e com lote 64/micro-lote 32.

```sh
python3 test_web_gguf.py
python3 bench_web_chat.py .tmp/maple-run --profile gemma-26b-maple \
  --threads 6 --tokens 128 --backend /caminho/llama-server
python3 render_web_chat_recording.py .tmp/maple-run gemma4-26b-teste.mp4 --repetition
```

Para testar a API com seus próprios prompts:

```sh
python3 serve_web_chat.py --profile gemma-26b-maple \
  --threads 6 --backend /caminho/llama-server
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-26b-a4b-maple-iq2-xxs","messages":[{"role":"user","content":"What is an idempotency key?"}],"stream":true}'
```

## Resultado bruto: velocidade passou, chat em português não

Cloud CPU AMD EPYC 9V74, seis threads de inferência:

| Métrica | Turno 1 | Turno 2 com histórico |
| --- | ---: | ---: |
| TTFT no cliente | 1,656 s | 4,190 s |
| Prefill no backend | 1,653 s | 4,186 s |
| Tokens processados no prefill | 72 | 183 |
| Velocidade de prefill | 43,56 tok/s | 43,72 tok/s |
| Tokens gerados | 128 | 128 |
| Velocidade de geração | 16,16 tok/s | 15,26 tok/s |
| Qualidade | repetição depois de poucas palavras | mistura de idiomas e repetição |

A inicialização até a API estar pronta levou **105,45 s**, dos quais
**104,55 s** foram download e verificação (71 pedidos Range). O pico estimado
para pesos mais processos foi **5,19 GB** (RSS máximo do backend: **5,16 GB**).
O teste externo conta o tamanho inteiro do memfd mais RSS anônimo e de
arquivos do backend e RSS do cliente, sem recobrar os pesos compartilhados.
Amostra os processos e encerra ao observar mais de 5,50 GB estimados ou swap.
Isso não é um limite de VM nem prova em um dispositivo físico de 6 GB.

A checagem de aritmética retornou 4. Isso e o campo `verified` dos logs
validam o transporte SSE e a inferência local, não a qualidade dos turnos.
O vídeo é um replay dos fragmentos SSE com tempos reais nas respostas.
Só o carregamento foi acelerado.

## O 26B sem poda é outro resultado

O [IQ1_S integral](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-i1-GGUF/tree/2758390afaf21eff610fa762736f72edab4c7df6)
mede 8,29 GB. O diretório do GGUF mostra 4,28 GB só nas projeções
`ffn_down_exps`, em IQ4_NL/Q4_0: as linhas têm 704 valores, incompatíveis
com blocos de 256 sem adaptar o layout. O rótulo IQ1_S não significa que
todo o modelo está nessa quantização. Já o [BF16 remoto](GEMMA4-SERVER.md)
gerou com cerca de 4 GB de RSS, sem poda, mas a rede não deu cadência
de chat. Nenhum dos dois valida o 26B integral e interativo em 6 GB.

Em uma segunda passagem, avaliamos dois prompts em português e suas versões
em inglês, com duas amostragens (temperaturas 0,4 e 0,8, seed 42).
Penalizar repetição evitou o ciclo idêntico, mas **as quatro respostas aos
prompts em português misturaram idiomas ou responderam em inglês**.
Nos prompts em inglês, a resposta sobre gravação durável melhorou, mas a
recomendação de checar a cobrança no banco antes de chamar o provedor ainda
deixa aberta a janela de falha descrita no próprio teste. Não tratamos
a velocidade nem a menção à idempotência como evidência de chat confiável.
