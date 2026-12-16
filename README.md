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

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest
```

## Roteiro

A evolução prevista inclui recuperação híbrida com *embeddings* e *reranking*, compressão extrativa e abstrativa dos trechos selecionados, contagem exata de tokens por *tokenizer* do provedor, roteamento de consultas por complexidade (modelo menor para tarefas simples), memória de tarefas e de soluções já resolvidas para reaproveitamento, e uma bateria de avaliação que mensure simultaneamente a economia de tokens e a fidelidade das respostas.

## Licença

A definir.
