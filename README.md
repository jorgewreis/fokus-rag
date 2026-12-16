# fokus-rag

Camada de recuperação aumentada por geração (RAG) concebida para **reduzir o consumo de tokens** em consultas a modelos de linguagem e, ao mesmo tempo, **melhorar a qualidade na execução de tarefas e na resolução de problemas**.

## Fundamento

O custo de uma consulta a um modelo de linguagem cresce com o volume de contexto enviado. A prática ingênua de anexar documentos inteiros ao *prompt* eleva o gasto e dilui a informação relevante em meio a ruído, o que costuma degradar a resposta. O `fokus-rag` parte da premissa inversa: enviar ao modelo apenas o mínimo de contexto necessário, selecionado por relevância e limitado por um orçamento explícito de tokens.

## Mecanismos da versão 0.1

O fluxo compreende cinco etapas encadeadas. Os documentos são fragmentados em trechos que respeitam parágrafos e sentenças, com teto de tokens por trecho (`chunking.py`). Os trechos são indexados e recuperados por BM25, algoritmo lexical em Python puro, sem dependências externas (`retrieval.py`). Os candidatos são então empacotados sob um orçamento de tokens, descartando trechos de baixa pontuação relativa e trechos redundantes por similaridade de Jaccard (`budget.py`). Consultas equivalentes, ainda que reordenadas, são servidas por um cache LRU cuja chave é a consulta normalizada, invalidado a cada novo documento (`cache.py`). Por fim, o pipeline monta o *prompt* e informa a economia obtida frente ao envio do corpus integral (`pipeline.py`).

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

O `fokus-rag` não é uma rede neural treinada, mas uma camada adaptativa que se aperfeiçoa com o uso, a partir de quatro sinais persistidos em `.fokus/store.json` (arquivo pequeno, legível e versionável). O primeiro é o *prior* por trecho: trechos declarados úteis ascendem no ranking e os irrelevantes descem, de modo limitado a um fator entre 0,5 e 1,5. O segundo são as associações de vocabulário: termos da consulta passam a ser vinculados aos termos dos trechos úteis, corrigindo o descompasso entre a linguagem da pergunta e a do documento. O terceiro é a memória de soluções: problemas já resolvidos são devolvidos de imediato, sem nova recuperação, o que representa a maior economia possível. O quarto é a escala de orçamento: o feedback "insuficiente" amplia o contexto e o feedback "excessivo" o reduz, convergindo para o menor contexto que resolve a tarefa.

## CLI

```bash
fokus index                       # indexa o projeto (incremental; detecta arquivos alterados)
fokus ask "pergunta" --budget 800 # devolve o contexto mínimo e a economia obtida
fokus feedback --all-useful       # ou --useful ids --irrelevant ids --insufficient --excessive
fokus solved "problema" --answer "solução verificada"
fokus stats                       # resume o que já foi aprendido
fokus eval casos.jsonl            # compara acerto e tokens, sem e com aprendizado
```

O arquivo de casos contém uma linha JSON por caso, por exemplo `{"query": "...", "relevant": ["src/modulo.py"]}`.

## Estado aprendido

O estado fica em `$FOKUS_DIR/store.json` (padrão: `.fokus/store.json` no projeto). Ele contém apenas estatísticas, termos associados e soluções memorizadas, nunca o corpus, e cada prior de trecho é atrelado ao hash do conteúdo, de modo que não vale para texto já alterado. Para projetos públicos, e para manter o aprendizado entre sessões e máquinas, este repositório guarda o estado de projetos públicos em `state/<projeto>/` (hoje `state/fokus`). O repositório é público, de modo que o estado de projetos privados (como `state/personal-jarvis`) permanece apenas na máquina local, ignorado pelo Git, e nunca deve ser versionado aqui. Uso: `FOKUS_DIR=<clone-do-fokus-rag>/state/fokus fokus ask "..."` na raiz do projeto e, ao final, commit e push de `state/`. Arquivos com aparência de segredo (`.env*`, chaves, tokens, cofres, senhas) nunca são indexados.

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest
```

## Roteiro

A evolução prevista inclui recuperação híbrida com *embeddings* e *reranking*, compressão extrativa e abstrativa dos trechos selecionados, contagem exata de tokens por *tokenizer* do provedor, roteamento de consultas por complexidade (modelo menor para tarefas simples), compartilhamento do aprendizado entre projetos e uma bateria de avaliação ampliada que mensure a fidelidade das respostas, e não apenas a recuperação.

## Licença

MIT (ver `LICENSE`), permissiva e compatível com o uso em projetos públicos e privados.
