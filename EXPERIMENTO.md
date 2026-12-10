# Experimento de paginação do Gemma 4 E4B IT

Na raiz da branch, com Python 3.11+ e PyTorch para CPU:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python engine.py probe
python engine.py generate --prompt "Qual é a capital do Brasil?" --max-new-tokens 1
```

No PowerShell, ative com `.venv\Scripts\Activate.ps1`. O probe usa somente a biblioteca padrão. Ele lê o cabeçalho e uma linha da tabela de embeddings e imprime o SHA-256. A geração usa Transformers 5.5.0, CPU e bfloat16. A origem é o arquivo safetensors oficial, na revisão fixada em `engine.py`. O programa exige HTTP 206 com o intervalo exato. Os pesos ficam em memória. Os quatro arquivos auxiliares de configuração, vocabulário e template passam por um diretório temporário. O prompt e o estado de geração ficam no processo local.

As entradas usam linhas individuais das duas tabelas de embedding. Cada bloco do decoder recebe seus parâmetros durante a execução e os libera depois. A projeção final percorre o vocabulário em blocos de 8192 linhas. Mesmo um único token requer vários GB de tráfego. Cada novo token relê os pesos densos. O contador em stderr mede os bytes de checkpoint recebidos com sucesso e exclui os metadados do tokenizador. A geração também envia para stderr os IDs gerados, o tempo até o primeiro token (inclui inicialização), a média de tokens/s de ponta a ponta e o pico de memória residente do processo. Cada requisição carrega dados para a operação em curso.

## Validação

`python smoke_test.py` compara três passos de geração da CLI com Transformers em um Gemma minúsculo de pesos determinísticos, usando um transporte de intervalos simulado. Para comparar com o download de desktop da mesma revisão, use o utilitário separado:

```sh
python reference.py "/caminho/para/gemma-4-E4B-it" probe
python reference.py "/caminho/para/gemma-4-E4B-it" generate --prompt "Qual é a capital do Brasil?" --max-new-tokens 1
```

O SHA-256 da linha 2 e a saída de geração podem ser comparados com os comandos web na mesma máquina.
