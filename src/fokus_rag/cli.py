"""CLI `fokus`: index | ask | feedback | solved | stats | eval."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .evaluation import benchmark, evaluate, load_cases
from .fsutil import force_utf8_output
from .workspace import Workspace, session_key


def _session_hint_due(ws: Workspace) -> bool:
    """Aviso de sessão: uma vez por diretório de estado, salvo FOKUS_SESSION_HINT=always|0."""
    mode = os.environ.get("FOKUS_SESSION_HINT", "").strip().lower()
    if mode in {"0", "never", "off", "false"}:
        return False
    if mode == "always":
        return True
    marker = ws.dir / "session-hint.shown"
    if marker.exists():
        return False
    try:
        ws.dir.mkdir(parents=True, exist_ok=True)
        marker.touch()
    except OSError:
        pass
    return True


def _ids(value: str | None) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def main(argv: list[str] | None = None) -> int:
    force_utf8_output()
    p = argparse.ArgumentParser(prog="fokus", description="RAG com economia de tokens e aprendizado contínuo")
    p.add_argument("--root", default=".", help="raiz do projeto (padrão: diretório atual)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="indexa/atualiza arquivos do projeto")
    s.add_argument("paths", nargs="*", help="pastas/arquivos relativos à raiz (padrão: .)")

    s = sub.add_parser("ask", help="recupera o contexto mínimo para uma consulta")
    s.add_argument("query")
    s.add_argument("--budget", type=int, default=800, help="orçamento base de tokens do contexto")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("feedback", help="ensina o sistema sobre a última consulta")
    s.add_argument("--useful", help="ids úteis separados por vírgula")
    s.add_argument("--irrelevant", help="ids irrelevantes separados por vírgula")
    s.add_argument("--all-useful", action="store_true", help="marca todos os trechos exibidos como úteis")
    s.add_argument("--insufficient", action="store_true", help="faltou contexto")
    s.add_argument("--excessive", action="store_true", help="sobrou contexto")

    s = sub.add_parser("solved", help="memoriza um problema resolvido")
    s.add_argument("query")
    s.add_argument("--answer", required=True)

    sub.add_parser("stats", help="mostra o que já foi aprendido")

    s = sub.add_parser("eval", help="avalia com casos em JSONL: {query, relevant:[doc_id]}")
    s.add_argument("cases")
    s.add_argument("--budget", type=int, default=800)
    s.add_argument("--benchmark", action="store_true",
                   help="compara com bases realistas (arquivos esperados inteiros e grep top-N)")
    s.add_argument("--grep-top", type=int, default=3, help="N arquivos da base grep (padrão: 3)")
    s.add_argument("--details", action="store_true", help="inclui o resultado por caso no benchmark")

    args = p.parse_args(argv)
    if args.cmd == "ask" and args.budget <= 0:
        p.error("--budget deve ser um inteiro positivo")
    ws = Workspace(args.root)

    if args.cmd == "index":
        print(json.dumps(ws.index(args.paths or None)))
    elif args.cmd == "ask":
        r = ws.ask(args.query, args.budget)
        if args.json:
            print(json.dumps({"solution": r.solution, "context": r.context, "ids": [c.id for c in r.chunks],
                              "ranges": {c.id: c.lines for c in r.chunks},
                              "context_tokens": r.context_tokens, "savings": round(r.savings_ratio, 3)},
                             ensure_ascii=False))
        elif r.solution:
            print(f"[SOLUÇÃO MEMORIZADA]\n{r.solution}")
        else:
            print(r.context or "(nenhum trecho relevante encontrado)")
            print(f"\n-- fokus: {r.context_tokens} tokens, {r.savings_ratio:.0%} a menos que o corpus; "
                  f"ids: {', '.join(c.id for c in r.chunks)}", file=sys.stderr)
        if not os.environ.get("FOKUS_SESSION", "").strip() and _session_hint_due(ws):
            print(
                f"-- fokus: sessão '{ws.session}' derivada do processo pai; se o `fokus feedback` rodar "
                "a partir de outro processo pai, defina FOKUS_SESSION=<id> igual no ask e no feedback "
                "(este aviso aparece uma vez por diretório de estado; FOKUS_SESSION_HINT=always repete, "
                "FOKUS_SESSION_HINT=0 desliga)",
                file=sys.stderr,
            )
    elif args.cmd == "feedback":
        last = ws.last_result()
        useful = [c.id for c in last.chunks] if args.all_useful else _ids(args.useful)
        ws.feedback(useful, _ids(args.irrelevant), args.insufficient, args.excessive)
        print("feedback registrado")
    elif args.cmd == "solved":
        ws.solved(args.query, args.answer)
        print("solução memorizada")
    elif args.cmd == "stats":
        summary = ws.store.summary()
        summary.update(ws.index_stats())
        print(json.dumps(summary, indent=1))
    elif args.cmd == "eval":
        cases = load_cases(args.cases)
        if args.benchmark:
            report = benchmark(ws, cases, args.budget, args.grep_top)
            if not args.details:
                report.pop("per_case", None)
            print(json.dumps(report, indent=1, ensure_ascii=False))
        else:
            print(json.dumps({"sem_aprendizado": evaluate(ws, cases, False, args.budget),
                              "com_aprendizado": evaluate(ws, cases, True, args.budget)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
