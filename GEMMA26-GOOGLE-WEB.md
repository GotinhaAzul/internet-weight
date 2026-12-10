# Gemma 4 26B do Google, inglês: inferência rápida, qualidade insuficiente

Origem: [Google QAT Q4_0 GGUF, revisão fixada](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/tree/d1c082be9cf3c8a514acf63b8761f4b41935842e), 14.439.363.584 bytes.
O launcher lê os intervalos pela web, calcula o SHA-256 integral, requantiza
direto para um memfd selado e o entrega ao llama.cpp. O checkpoint oficial
é a origem, **não a quantização final**, que foi produzida na partida.
Mantivemos 128 especialistas em cada camada. Para usar TQ1_0 com as
projeções de largura 704, inserimos zeros para chegar a 768. A tabela de
tokens foi para Q2_K e as camadas densas elegíveis para TQ1_0.

## Execução real

CPU da nuvem AMD EPYC 9V74, seis threads, contexto de 448, llama.cpp b13046.
O servidor carregou **5.969.246.720 B** de pesos requantizados somente em RAM.
Pico estimado de pesos mais processos: **6,394 GB (5,955 GiB)**. RSS do
backend: **6,361 GB**. Zero swap, nenhum arquivo persistente de pesos.
Isso não atinge 6 GB decimais e não valida um computador físico de 6 GiB.

| Métrica | Turno 1 | Turno 2 |
|---|---:|---:|
| Primeiro texto no cliente | 1,632 s | 5,214 s |
| Prefill | 1,626 s | 5,211 s |
| Tokens de prefill processados | 58 | 175 |
| Prefill tok/s | 35,66 | 33,58 |
| Decode tok/s | 20,26 | 19,47 |
| Tokens de saída | 128 | 128 |

A partida levou **504,94 s**, dos quais **503,56 s** foram leitura da web e
requantização. Não houve rede no caminho dos tokens.
Os dois turnos em inglês produziram texto sem sentido e o teste independente
de aritmética `2 + 2` também falhou. **O resultado não valida chat utilizável.**
Ele não demonstra defeito ou repetição no checkpoint oficial inalterado; a
requantização agressiva é uma variável introduzida pelo experimento.

## Reproduzir

Linux, `llama-server` b13046 com `libggml-base.so` ao lado, e swap
desabilitado. A memória é estimada pelo tamanho do memfd e RSS privado
mais arquivos dos processos, sem contar páginas mapeadas duas vezes.

```sh
python3 official26_web_transcode.py --plan --library /caminho/libggml-base.so
python3 bench_web_chat.py .tmp/google-mixed \
  --profile gemma-26b-google-experimental --threads 6 --tokens 128 \
  --backend /caminho/llama-server
python3 render_web_chat_recording.py .tmp/google-mixed teste.mp4 --quality-failed
```

O benchmark deste teste **deve falhar** na sanidade de aritmética. A gravação
reproduz os fragmentos SSE reais; abrevia a partida, não a geração.
