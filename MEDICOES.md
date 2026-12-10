# Medições de paginação BF16

Checkpoint de trabalho iniciado em `92a3eaa`. Origem oficial na revisão registrada em `engine.py`. O ambiente de medição é a VM de nuvem, Python 3.12, PyTorch 2.11.0+cpu e Transformers 5.5.0.

Medição preliminar com oito intervalos da tabela de embeddings, repetidos na mesma ordem por configuração. A taxa é o total útil dividido pelo tempo de parede. Houve sobreposição com outros testes e possível aquecimento de cache da CDN entre rodadas. Os números orientam os próximos testes.

| MiB por intervalo | Workers | MiB úteis | Tempo (s) | MiB/s |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 32 | 38,83 | 0,82 |
| 4 | 8 | 32 | 11,20 | 2,86 |
| 16 | 1 | 128 | 112,91 | 1,13 |
| 16 | 4 | 128 | 61,88 | 2,07 |
| 16 | 8 | 128 | 11,38 | 11,25 |

O cabeçalho safetensors (281.048 bytes) levou 20,49 e 26,16 s em duas execuções. Para intervalos de 4 MiB com oito workers, a soma dos tempos até a resposta foi 86,46 s e a soma das leituras do corpo foi 2,13 s. Como os workers rodam em paralelo e intermediários podem aguardar dados antes de enviar os cabeçalhos, esses tempos descrevem a observação do cliente.

```sh
python bench_http.py --mib 16 --workers 1 4 8
python bench_http.py --mib 16 --workers 8 4 1
OMP_NUM_THREADS=4 python engine.py generate --http-workers 8 --prefetch-next-layer --progress
```

O teste HTTP reduzido manteve os IDs `[4, 4, 4]`, os intervalos e os casos de erro do baseline após a alteração de instrumentação. A execução oficial entrou na geração. Ainda falta medir primeiro token e equivalência oficial, comparar as fases com uma amostra representativa de tráfego HTTP e repetir os testes. As medições parciais ainda não estabelecem um platô.
