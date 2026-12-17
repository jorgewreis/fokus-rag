"""Papel do arquivo (implementação, teste, documentação, visão, dados) e equivalências PT<->EN.

Tudo é heurístico, geral e determinístico: usa só o caminho/extensão e os termos da consulta.
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath

CODE_EXTENSIONS = frozenset({
    ".py", ".php", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".kt",
    ".rb", ".cs", ".c", ".h", ".cpp", ".hpp", ".swift", ".scala", ".ex", ".exs", ".vue", ".svelte",
})

# multiplicador padrão por papel (implementação = 1.0)
ROLE_WEIGHTS = {
    "impl": 1.0,
    "other": 0.9,
    "test": 0.7,
    "view": 0.75,
    "docs": 0.8,
    "data": 0.6,
}

_TEST_DIRS = frozenset({"test", "tests", "__tests__", "testing", "e2e", "playwright", "cypress", "spec", "specs"})
_TEST_FILE = re.compile(r"(^test_|_test\.|\.test\.|\.spec\.|test\.(php|py|js|ts|tsx|jsx)$)", re.I)
_VIEW_DIRS = frozenset({"views", "templates", "mockup", "mockups", "prototypes"})
_DOC_DIRS = frozenset({"docs", "doc", "documentation"})
_DATA_DIRS = frozenset({"migrations", "fixtures", "seeds", "seeders", "catalogs", "snapshots", "__snapshots__"})
_DATA_EXT = frozenset({".json", ".csv", ".sql", ".xml", ".yaml", ".yml", ".lock"})
_DATA_NAME = re.compile(r"(dump|catalog|fixture|snapshot|seed)", re.I)


def file_role(doc_id: str) -> str:
    """Classifica o arquivo: impl, test, view, docs, data ou other."""
    path = PurePosixPath(doc_id)
    low = path.name.lower()
    dirs = [p.lower() for p in path.parts[:-1]]
    suffix = path.suffix.lower()
    if set(dirs) & _TEST_DIRS or _TEST_FILE.search(low) or low == "conftest.py":
        return "test"
    if low.endswith(".blade.php") or set(dirs) & _VIEW_DIRS or suffix in {".html", ".htm"}:
        return "view"
    if set(dirs) & _DATA_DIRS or (suffix in _DATA_EXT and _DATA_NAME.search(low)):
        return "data"
    if ".github" in dirs and "workflows" in dirs:
        return "other"
    if low.startswith(("readme", "changelog", "changes", "history")) or suffix in {".md", ".mdx", ".rst"} \
            or set(dirs) & _DOC_DIRS:
        return "docs"
    if suffix in {".json", ".csv", ".sql", ".lock"}:
        return "data"
    if suffix in CODE_EXTENSIONS:
        return "impl"
    return "other"


# termos da consulta (normalizados: minúsculas, sem acento) que indicam interesse explícito no papel
_INTENT = {
    "test": frozenset({"teste", "testes", "test", "tests", "testing", "playwright", "e2e", "spec",
                       "specs", "pytest", "phpunit", "vitest", "jest", "cobertura"}),
    "docs": frozenset({"readme", "doc", "docs", "documentacao", "documento", "documentos",
                       "changelog", "guia", "manual", "roteiro", "plano", "planos", "adr", "deploy",
                       "deployment", "implantacao", "workflow", "workflows", "instalar", "instalacao",
                       "install", "licenca", "license", "contribuir"}),
    "view": frozenset({"blade", "view", "views", "template", "templates", "tela", "telas", "pagina",
                       "paginas", "layout", "html", "formulario", "mockup", "prototipo"}),
    "data": frozenset({"migration", "migrations", "migracao", "migracoes", "dump", "catalogo", "catalogos",
                       "catalog", "fixture", "fixtures", "seed", "seeds", "seeder", "schema", "esquema"}),
}


def role_weights(query_terms: set[str]) -> dict[str, float]:
    """Pesos por papel para a consulta; papel pedido explicitamente volta a 1.0 (testes: 1.1)."""
    weights = dict(ROLE_WEIGHTS)
    for role, words in _INTENT.items():
        if query_terms & words:
            weights[role] = 1.1 if role == "test" else 1.0
    if query_terms & _INTENT["docs"]:
        weights["other"] = 1.0  # workflows e configurações em perguntas de deploy/instalação
    return weights


# grupos de equivalência PT<->EN do domínio de desenvolvimento (termos normalizados, sem acento)
_GROUPS = [
    {"autenticacao", "autenticar", "authentication", "auth", "authenticate"},
    {"sessao", "session"},
    {"permissao", "permission", "autorizacao", "authorization", "grant", "concessao"},
    {"usuario", "user"},
    {"assinatura", "subscription", "signature"},
    {"limite", "limit"},
    {"cobranca", "billing", "pagamento", "payment"},
    {"fila", "queue"},
    {"migracao", "migration", "migrate"},
    {"sincronizacao", "sincronizar", "sync", "synchronization"},
    {"rota", "route", "router"},
    {"configuracao", "configurar", "config", "configuration", "settings"},
    {"banco", "database", "db"},
    {"chave", "key"},
    {"senha", "password"},
    {"convite", "invite", "invitation"},
    {"sigilo", "sigiloso", "secrecy", "confidential"},
    {"exclusao", "excluir", "apagar", "deletion", "delete", "wipe"},
    {"verificado", "verificada", "verificacao", "verificar", "verified", "verification", "verify"},
    {"administrador", "administracao", "admin"},
    {"cadastro", "cadastrar", "registro", "registrar", "register", "registration"},
    {"recuperacao", "recuperar", "recovery", "recover"},
    {"arquivo", "file"},
    {"busca", "buscar", "pesquisa", "search"},
    {"erro", "error"},
    {"requisicao", "solicitacao", "request"},
    {"resposta", "response"},
    {"conta", "account"},
    {"endereco", "address"},
    {"telefone", "phone"},
    {"imovel", "imoveis", "property", "properties"},
    {"cliente", "client", "customer"},
    {"expirar", "expiracao", "expira", "expire", "expiration", "expiry"},
    {"anonimizacao", "anonimizar", "anonymize", "anonymization"},
    {"validacao", "validar", "validation", "validate", "validator"},
    {"criptografia", "criptografar", "crypto", "encryption", "encrypt"},
    {"notificacao", "notification", "notify"},
    {"relatorio", "report"},
    {"processo", "process"},
    {"pessoa", "person", "people"},
    {"organizacao", "organization", "org"},
    {"equipe", "team"},
    {"evento", "event"},
    {"mensagem", "message"},
    {"envio", "enviar", "send"},
    {"armazenamento", "storage"},
    {"imagem", "image"},
    {"ambiente", "environment", "env"},
    {"seguranca", "security"},
    {"auditoria", "audit"},
    {"privacidade", "privacy"},
]

_EQUIV: dict[str, set[str]] = {}
for _g in _GROUPS:
    for _t in _g:
        _EQUIV.setdefault(_t, set()).update(_g - {_t})

TRANSLATION_WEIGHT = 0.5


def translate_terms(query_terms: set[str], weight: float = TRANSLATION_WEIGHT) -> dict[str, float]:
    """Termos equivalentes no outro idioma, com peso menor que o termo original."""
    extra: dict[str, float] = {}
    for term in query_terms:
        for other in _EQUIV.get(term, ()):
            if other not in query_terms:
                extra[other] = max(extra.get(other, 0.0), weight)
    return extra
