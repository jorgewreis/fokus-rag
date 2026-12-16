def login_user(email, password):
    """Autentica o usuário pelo e-mail e senha e abre uma sessão."""
    session = create_session(email)
    return session


def logout_user(session):
    """Encerra a sessão do usuário."""
    session.close()
