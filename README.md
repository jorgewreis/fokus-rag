# fokus-rag

Camada de recuperação aumentada por geração (RAG) concebida para **reduzir o consumo de tokens** em consultas a modelos de linguagem e, ao mesmo tempo, **melhorar a qualidade na execução de tarefas e na resolução de problemas**.

## Fundamento

O custo de uma consulta a um modelo de linguagem cresce com o volume de contexto enviado. A prática ingênua de anexar documentos inteiros ao *prompt* eleva o gasto e dilui a informação relevante em meio a ruído, o que costuma degradar a resposta. O `fokus-rag` parte da premissa inversa: enviar ao modelo apenas o mínimo de contexto necessário, selecionado por relevância e limitado por um orçamento explícito de tokens.

## Mecanismos da versão 0.1

O fluxo compreende cinco etapas encadeadas. Os documentos são fragmentados em trechos que respeitam parágrafos e sentenças, com teto de tokens por trecho (`chunking.py`). Os trechos são indexados e recuperados por BM25, algoritmo lexical em Python puro, sem dependências externas (`retrieval.py`). Os candidatos são então empacotados sob um orçamento de tokens, descartando trechos de baixa pontuação relativa e trechos redundantes por similaridade de Jaccard (`budget.py`). Na API Python, consultas equivalentes, ainda que reordenadas, são servidas por um cache LRU em memória cuja chave é a consulta normalizada, invalidado a cada novo documento (`cache.py`); como cada chamada da CLI é um processo novo, esse cache não é reaproveitado entre comandos. Por fim, o pipeline monta o *prompt* e informa a economia obtida frente ao envio do corpus integral (`pipeline.py`).

## Uso

```python
from fokus_rag import FokusRAG

rag = FokusRAG(chunk_tokens=180)
rag.add_document("norma-01", open("norma-01.txt", encoding="utf-8").read())

resultado = rag.retrieve("Qual o prazo para recurso administrativo?", budget_tokens=800)
print(f"Economia de tokens: {resultado.savings_ratio:.0%}")
prompt = resultado.prompt()  # enviar ao modelo de linguagem de sua escolha
```

## Aprendizado contínuo (versão 0.2)

O `fokus-rag` não é uma rede neural treinada, mas uma camada adaptativa que se aperfeiçoa com o uso, a partir de quatro sinais persistidos em `$FOKUS_DIR/store.json` (arquivo pequeno e legível). O primeiro é o *prior* por trecho: trechos declarados úteis ascendem no ranking e os irrelevantes descem, de modo limitado a um fator entre 0,5 e 1,5. O segundo são as associações de vocabulário: termos da consulta passam a ser vinculados aos termos dos trechos úteis, corrigindo o descompasso entre a linguagem da pergunta e a do documento. O terceiro é a memória de soluções: problemas já resolvidos são devolvidos de imediato, sem nova recuperação, o que representa a maior economia possível. O quarto é a escala de orçamento: o feedback "insuficiente" amplia o contexto e o feedback "excessivo" o reduz, convergindo para o menor contexto que resolve a tarefa.

## CLI

```bash
fokus index [pastas...]           # lista o que será indexado e, opcionalmente, limita as pastas
fokus ask "pergunta" --budget 800 # devolve o contexto mínimo e a economia obtida
fokus feedback --all-useful       # ou --useful ids --irrelevant ids --insufficient --excessive
fokus solved "problema" --answer "solução verificada"
fokus stats                       # resume o que já foi aprendido
fokus eval casos.jsonl            # compara acerto e tokens, sem e com aprendizado
 fokus eval casos.eval.jsonl --benchmark  # recall, MRR e economia contra bases realistas
```

O arquivo de casos contém uma linha JSON por caso, por exemplo `{"query": "...", "relevant": ["src/modulo.py"]}`.

`fokus index` informa quantos arquivos entram no corpus e grava as pastas escolhidas. O índice em si é mantido e atualizado pelo `fokus ask` (veja abaixo).

No PowerShell (Windows):

```powershell
$env:FOKUS_DIR="<clone-do-fokus-rag>/state/<projeto>"
fokus ask "pergunta"
$env:FOKUS_SESSION="minha-sessao"   # opcional: separa a última consulta por sessão
```

## Índice persistido e incremental

Cada projeto mantém um índice SQLite em `$FOKUS_DIR/index.sqlite` (permissão 0600, ao lado do `store.json`). Ele guarda, por arquivo, o caminho, o mtime, o tamanho e o hash do conteúdo, além dos trechos e das listas invertidas de termos. A cada `fokus ask`:

- arquivos com mesmo mtime e tamanho são reaproveitados sem leitura;
- se mtime ou tamanho mudou, o conteúdo é lido e o hash decide se houve alteração real (um `touch` sem mudança não reindexa);
- arquivos novos são indexados e arquivos removidos saem do índice;
- o índice é descartado e refeito quando muda o formato do índice, a versão do fokus, o tamanho dos trechos ou o código de fragmentação, tokenização e filtro de arquivos.

A busca lê apenas as listas dos termos da consulta, sem carregar o índice inteiro. `FOKUS_NO_INDEX_CACHE=1` desliga o índice persistido e volta a indexar tudo em memória. Se o SQLite falhar (disco somente leitura, banco corrompido), o fokus avisa e indexa em memória. `fokus stats` mostra arquivos, trechos, tamanho e idade do índice, e indica se ele será refeito na próxima consulta.

O índice contém o texto dos trechos do projeto, por isso segue as mesmas regras do estado: `index.sqlite`, `index.sqlite-wal` e `index.sqlite-shm` são ignorados pelo Git e nunca devem ser versionados para projetos privados. No monorepo fokus (~7,5 mil arquivos rastreados), o índice ocupa cerca de 95 MB.

## Qualidade da recuperação

- BM25 com `k1=1.2` e `b=0.75`.
- Reforço quando os termos da pergunta aparecem no caminho, no nome do arquivo ou em nomes de funções, classes, interfaces etc. definidos no trecho. Um trecho cujo caminho ou símbolo casa com a pergunta pode entrar mesmo sem o termo no conteúdo.
- Normalização leve: minúsculas, remoção de acentos e, para plurais em português/inglês, a forma sem o "s" final é acrescentada como termo extra (a forma original é mantida).
- Trechos quase idênticos ou contidos em outro trecho já escolhido são descartados no empacotamento.
- Peso por papel do arquivo: testes, documentação (README, CHANGELOG, `docs/`, `*.md`), visões/templates (`*.blade.php`, `views/`, `templates/`) e dados (migrações, dumps, catálogos, fixtures, `*.json`/`*.sql`) recebem multiplicador menor que o código de implementação, para que a implementação apareça antes. Se a pergunta pede explicitamente esse papel (por exemplo "teste", "README", "deploy", "blade", "migração"), o peso volta ao normal (`roles.py`).
- Equivalências PT<->EN do domínio de desenvolvimento: termos da pergunta acrescentam o equivalente no outro idioma com peso menor (por exemplo autenticação/auth, usuário/user, senha/password, limite/limit, convite/invite, sigilo/secrecy). O mapa é pequeno, fixo e offline.
- Corte por pontuação dentro do orçamento: o `--budget` continua sendo o teto, mas trechos com pontuação abaixo de 45% da melhor são descartados, para não completar o orçamento com trechos pouco relacionados. Trechos de pontuação próxima, comuns em perguntas que envolvem vários arquivos, são mantidos.
- Cada trecho devolvido traz o intervalo de linhas do arquivo, por exemplo `[src/app.py#3, L40-58]`; no `--json`, o campo `ranges` traz os intervalos por id. Os ids usados no `feedback` continuam no formato `arquivo#trecho`.
- Arquivos `*.eval.jsonl` (casos de avaliação) não são indexados, porque contêm as próprias perguntas e distorceriam o resultado.

## Avaliação com bases realistas

`fokus eval casos.eval.jsonl --benchmark [--grep-top N] [--details]` informa recall dos arquivos esperados, MRR e a economia de tokens contra duas bases realistas: ler por inteiro os arquivos esperados para a pergunta, e um agente que faz grep dos termos da pergunta e abre os N arquivos com mais ocorrências (padrão 3). A economia contra o corpus inteiro, mostrada pelo `ask`, superestima o ganho, porque um agente nunca envia o corpus inteiro.

Casos disponíveis em `eval/`: `fokus-rag.eval.jsonl` (16 perguntas sobre este repositório) e conjuntos pequenos para fokus, fokuslead, personal-jarvis e fokus-law-ondemand. O conjunto de teste fica em `tests/fixtures/evalproj/`.

## Sessão do feedback

Sem `FOKUS_SESSION`, a última consulta é associada ao processo pai. Se o `fokus ask` e o `fokus feedback` forem executados por processos diferentes (por exemplo, shells distintos), o feedback não encontra a consulta. Por isso, nesse caso, o `fokus ask` imprime em stderr um lembrete para definir `FOKUS_SESSION=<id>` igual nos dois comandos. O lembrete aparece uma vez por diretório de estado (marcador `session-hint.shown`); `FOKUS_SESSION_HINT=always` repete o aviso e `FOKUS_SESSION_HINT=0` o desliga.

## Busca híbrida

A busca híbrida com embeddings locais não foi incluída: exigiria dependências pesadas (modelo e runtime) ou download de modelo, contrariando o objetivo de manter o fokus só com a biblioteca padrão e offline. Fica como possibilidade futura, opcional e desligada por padrão.

## Estado aprendido

O estado fica em `$FOKUS_DIR/store.json` (padrão: `.fokus/store.json` no projeto). Ele contém estatísticas por trecho (os ids incluem o caminho do arquivo), termos associados às consultas e soluções memorizadas com o texto literal da pergunta e da resposta, nunca o corpus. Cada prior de trecho é atrelado ao hash do conteúdo, de modo que não vale para texto já alterado.

Este repositório é público. Por isso:

- o `.gitignore` ignora `state/*` por padrão e libera apenas `state/fokus/`, estado de um projeto público;
- o estado de projetos privados (por exemplo `state/personal-jarvis`) fica apenas na máquina local, ignorado pelo Git, e nunca deve ser versionado aqui;
- para versionar o estado de outro projeto público, acrescente uma exceção `!state/<projeto>/` ao `.gitignore`.

Uso: `FOKUS_DIR=<clone-do-fokus-rag>/state/fokus fokus ask "..."` na raiz do projeto e, ao final, commit e push de `state/fokus/` no fokus-rag somente se o projeto for público.

### Privacidade e concorrência

- `FOKUS_STORE_TEXT=0`: as soluções são gravadas apenas como termos normalizados da pergunta e hashes; o texto literal da pergunta e da resposta não vai para o disco. A solução continua sendo reconhecida, mas a resposta não é devolvida.
- `FOKUS_SESSION=<id>`: identifica a sessão do agente para o arquivo da última consulta usado pelo `feedback`. Sem ela, a sessão é o processo pai. O arquivo fica no diretório temporário com permissão 0600 (no Windows valem as permissões do perfil do usuário).
- Escritas no `store.json` usam trava entre processos e troca atômica, para que agentes simultâneos não percam atualizações.
- O `fokus` avisa quando o estado fica dentro do repositório do projeto, ou dentro de outro repositório git sem estar ignorado. Arquivos de trava (`store.json.lock`) e cópias de segurança (`store.json.*.bak`) são ignorados pelo Git.
- Estado corrompido é copiado para `store.json.corrompido-<data>.bak` e reiniciado; estado de versão não suportada é copiado e não é sobrescrito.

### Arquivos indexados

Em um repositório git, só entram arquivos rastreados ou não rastreados e não ignorados (`git ls-files --cached --others --exclude-standard`); fora de um repositório, os `.gitignore` são interpretados de forma simplificada. Links simbólicos não são seguidos. Não são indexados arquivos com aparência de segredo pelo nome (`.env*`, `.npmrc`, `.netrc`, `credentials*`, `id_rsa*`, `service-account*`, chaves, tokens, cofres, senhas) nem arquivos cujo conteúdo contenha padrões evidentes de segredo (cabeçalho de chave privada, chave de acesso AWS, tokens `sk-`, tokens do GitHub/Slack/Google, JWT). A detecção é heurística: não grave valores sensíveis nas perguntas nem nas soluções.

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest
```

## Roteiro

A evolução prevista inclui recuperação híbrida com *embeddings* e *reranking*, compressão extrativa e abstrativa dos trechos selecionados, contagem exata de tokens por *tokenizer* do provedor, roteamento de consultas por complexidade (modelo menor para tarefas simples), compartilhamento do aprendizado entre projetos e uma bateria de avaliação ampliada que mensure a fidelidade das respostas, e não apenas a recuperação.

## Licença

MIT (ver `LICENSE`), permissiva e compatível com o uso em projetos públicos e privados.
